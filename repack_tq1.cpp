// Bit-exact lossless GGUF repacker: GGML_TYPE_TQ1_0 (34) -> GGML_TYPE_Q2_0 (42) or GGML_TYPE_Q4_0 (2).
// Preserves all GGUF KV metadata (including prism.hadamard.*) byte-for-byte so Loyal 6GB runs 100% on Apple Metal GPU.
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

static constexpr uint32_t GGML_TYPE_Q4_0  = 2;
static constexpr uint32_t GGML_TYPE_TQ1_0 = 34;
static constexpr uint32_t GGML_TYPE_Q2_0  = 42;

static constexpr size_t QK_K = 256;
static constexpr size_t BLOCK_TQ1_0_BYTES = 54; // qs[48] + qh[4] + fp16 d
static constexpr size_t BLOCK_Q2_0_BYTES  = 18; // fp16 d + qs[16] (64 weights)
static constexpr size_t BLOCK_Q4_0_BYTES  = 18; // fp16 d + qs[16] (32 weights)

static inline int tq1_0_trit(uint8_t b, int n) {
    static constexpr uint8_t pow3[5] = {1, 3, 9, 27, 81};
    uint8_t q = static_cast<uint8_t>(b * pow3[n]);
    return static_cast<int>((static_cast<uint16_t>(q) * 3u) >> 8) - 1;
}

static inline void unpack_tq1_0_block(const uint8_t * blk, int8_t out_trits[256], uint16_t & out_d) {
    const uint8_t * qs = blk;
    const uint8_t * qh = blk + 48;
    std::memcpy(&out_d, blk + 52, 2);
    for (int r = 0; r < 160; ++r) {
        out_trits[r] = static_cast<int8_t>(tq1_0_trit(qs[r & 31], r >> 5));
    }
    for (int s = 0; s < 80; ++s) {
        out_trits[160 + s] = static_cast<int8_t>(tq1_0_trit(qs[32 + (s & 15)], s >> 4));
    }
    for (int s = 0; s < 16; ++s) {
        out_trits[240 + s] = static_cast<int8_t>(tq1_0_trit(qh[s & 3], s >> 2));
    }
}

static inline void pack_q2_0_from_tq1_0(const uint8_t * in_blk, uint8_t * out_4blks) {
    int8_t trits[256];
    uint16_t d = 0;
    unpack_tq1_0_block(in_blk, trits, d);
    for (int sb = 0; sb < 4; ++sb) {
        uint8_t * dst = out_4blks + sb * BLOCK_Q2_0_BYTES;
        std::memcpy(dst, &d, 2);
        uint8_t * qs = dst + 2;
        std::memset(qs, 0, 16);
        const int base = sb * 64;
        for (int j = 0; j < 64; ++j) {
            uint8_t code = static_cast<uint8_t>(trits[base + j] + 1); // -1->0, 0->1, +1->2
            qs[j >> 2] |= static_cast<uint8_t>(code << ((j & 3) * 2));
        }
    }
}

static inline void pack_q4_0_from_tq1_0(const uint8_t * in_blk, uint8_t * out_8blks) {
    int8_t trits[256];
    uint16_t d = 0;
    unpack_tq1_0_block(in_blk, trits, d);
    for (int sb = 0; sb < 8; ++sb) {
        uint8_t * dst = out_8blks + sb * BLOCK_Q4_0_BYTES;
        std::memcpy(dst, &d, 2);
        uint8_t * qs = dst + 2;
        const int base = sb * 32;
        for (int j = 0; j < 16; ++j) {
            uint8_t lo = static_cast<uint8_t>(trits[base + j] + 8);      // 7, 8, 9
            uint8_t hi = static_cast<uint8_t>(trits[base + j + 16] + 8); // 7, 8, 9
            qs[j] = static_cast<uint8_t>((lo & 0x0Fu) | (hi << 4));
        }
    }
}

static int run_self_test() {
    uint32_t rng = 0x12345678u;
    auto next_byte = [&]() -> uint8_t {
        rng = rng * 1664525u + 1013904223u;
        return static_cast<uint8_t>(rng >> 24);
    };
    for (int t = 0; t < 2000; ++t) {
        uint8_t blk[BLOCK_TQ1_0_BYTES];
        for (size_t i = 0; i < 52; ++i) blk[i] = next_byte();
        uint16_t d_in = 0x3C00u; // 1.0 in fp16
        std::memcpy(blk + 52, &d_in, 2);

        int8_t ref[256];
        uint16_t d_ref = 0;
        unpack_tq1_0_block(blk, ref, d_ref);

        // Verify Q2_0 bit-exact roundtrip
        uint8_t q2[4 * BLOCK_Q2_0_BYTES];
        pack_q2_0_from_tq1_0(blk, q2);
        for (int sb = 0; sb < 4; ++sb) {
            uint16_t d_out = 0;
            std::memcpy(&d_out, q2 + sb * BLOCK_Q2_0_BYTES, 2);
            assert(d_out == d_ref);
            const uint8_t * qs = q2 + sb * BLOCK_Q2_0_BYTES + 2;
            for (int j = 0; j < 64; ++j) {
                int code = (qs[j >> 2] >> ((j & 3) * 2)) & 0x03;
                int val = code - 1;
                if (val != ref[sb * 64 + j]) {
                    std::cerr << "FAIL q2_0 mismatch at block " << t << " idx " << (sb * 64 + j) << "\n";
                    return 1;
                }
            }
        }

        // Verify Q4_0 bit-exact roundtrip
        uint8_t q4[8 * BLOCK_Q4_0_BYTES];
        pack_q4_0_from_tq1_0(blk, q4);
        for (int sb = 0; sb < 8; ++sb) {
            uint16_t d_out = 0;
            std::memcpy(&d_out, q4 + sb * BLOCK_Q4_0_BYTES, 2);
            assert(d_out == d_ref);
            const uint8_t * qs = q4 + sb * BLOCK_Q4_0_BYTES + 2;
            for (int j = 0; j < 16; ++j) {
                int x0 = (qs[j] & 0x0F) - 8;
                int x1 = (qs[j] >> 4) - 8;
                if (x0 != ref[sb * 32 + j] || x1 != ref[sb * 32 + j + 16]) {
                    std::cerr << "FAIL q4_0 mismatch at block " << t << "\n";
                    return 1;
                }
            }
        }
    }
    std::cout << "SELF-TEST PASS: 2000 random TQ1_0 blocks verified bit-exact (0.000000 error) for Q2_0 and Q4_0\n";
    return 0;
}

template <typename T>
static T read_pod(std::ifstream & f) {
    T v{};
    f.read(reinterpret_cast<char *>(&v), sizeof(T));
    if (!f) {
        std::cerr << "Unexpected EOF reading POD\n";
        std::exit(2);
    }
    return v;
}

static std::string read_str(std::ifstream & f) {
    uint64_t len = read_pod<uint64_t>(f);
    std::string s(len, '\0');
    if (len > 0) {
        f.read(s.data(), static_cast<std::streamsize>(len));
        if (!f) {
            std::cerr << "Unexpected EOF reading string\n";
            std::exit(2);
        }
    }
    return s;
}

static void skip_gguf_value(std::ifstream & f, uint32_t vtype) {
    switch (vtype) {
        case 0: case 1: case 7: f.seekg(1, std::ios::cur); break;
        case 2: case 3:         f.seekg(2, std::ios::cur); break;
        case 4: case 5: case 6: f.seekg(4, std::ios::cur); break;
        case 10: case 11: case 12: f.seekg(8, std::ios::cur); break;
        case 8: {
            uint64_t len = read_pod<uint64_t>(f);
            f.seekg(static_cast<std::streamoff>(len), std::ios::cur);
            break;
        }
        case 9: {
            uint32_t elem_type = read_pod<uint32_t>(f);
            uint64_t count = read_pod<uint64_t>(f);
            if (elem_type == 0 || elem_type == 1 || elem_type == 7) {
                f.seekg(static_cast<std::streamoff>(count * 1), std::ios::cur);
            } else if (elem_type == 2 || elem_type == 3) {
                f.seekg(static_cast<std::streamoff>(count * 2), std::ios::cur);
            } else if (elem_type == 4 || elem_type == 5 || elem_type == 6) {
                f.seekg(static_cast<std::streamoff>(count * 4), std::ios::cur);
            } else if (elem_type == 10 || elem_type == 11 || elem_type == 12) {
                f.seekg(static_cast<std::streamoff>(count * 8), std::ios::cur);
            } else {
                for (uint64_t i = 0; i < count; ++i) skip_gguf_value(f, elem_type);
            }
            break;
        }
        default:
            std::cerr << "Unknown GGUF value type: " << vtype << "\n";
            std::exit(2);
    }
}

struct TensorInfo {
    std::string name;
    std::vector<uint64_t> dims;
    uint32_t orig_type = 0;
    uint32_t new_type  = 0;
    uint64_t orig_offset = 0;
    uint64_t orig_span   = 0;
    uint64_t new_offset  = 0;
    uint64_t new_nbytes  = 0;
    uint64_t n_elems     = 1;
};

static inline uint64_t align_up(uint64_t v, uint64_t align) {
    return (v + align - 1) / align * align;
}

int main(int argc, char ** argv) {
    if (argc == 2 && std::string(argv[1]) == "--self-test") {
        return run_self_test();
    }
    if (argc != 4) {
        std::cerr << "Usage: " << argv[0] << " --self-test\n"
                  << "       " << argv[0] << " <q2_0|q4_0> <input.gguf> <output.gguf>\n";
        return 2;
    }
    const std::string mode = argv[1];
    const std::string in_path = argv[2];
    const std::string out_path = argv[3];
    uint32_t target_type = 0;
    size_t target_bytes_per_256 = 0;
    if (mode == "q2_0") {
        target_type = GGML_TYPE_Q2_0;
        target_bytes_per_256 = 4 * BLOCK_Q2_0_BYTES; // 72
    } else if (mode == "q4_0") {
        target_type = GGML_TYPE_Q4_0;
        target_bytes_per_256 = 8 * BLOCK_Q4_0_BYTES; // 144
    } else {
        std::cerr << "Invalid mode: " << mode << " (expected q2_0 or q4_0)\n";
        return 2;
    }

    if (run_self_test() != 0) return 1;

    std::ifstream fin(in_path, std::ios::binary);
    if (!fin) {
        std::cerr << "Failed to open input: " << in_path << "\n";
        return 2;
    }
    fin.seekg(0, std::ios::end);
    const uint64_t file_size = static_cast<uint64_t>(fin.tellg());
    fin.seekg(0, std::ios::beg);

    char magic[4];
    fin.read(magic, 4);
    if (std::memcmp(magic, "GGUF", 4) != 0) {
        std::cerr << "Not a GGUF file\n";
        return 2;
    }
    const uint32_t version = read_pod<uint32_t>(fin);
    const uint64_t n_tensors = read_pod<uint64_t>(fin);
    const uint64_t n_kv = read_pod<uint64_t>(fin);
    if (version != 2 && version != 3) {
        std::cerr << "Unsupported GGUF version: " << version << "\n";
        return 2;
    }

    uint64_t alignment = 32;
    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key = read_str(fin);
        uint32_t vtype = read_pod<uint32_t>(fin);
        if (key == "general.alignment" && vtype == 4) {
            alignment = read_pod<uint32_t>(fin);
        } else {
            skip_gguf_value(fin, vtype);
        }
    }
    const uint64_t kv_end_pos = static_cast<uint64_t>(fin.tellg());

    std::vector<TensorInfo> tensors(n_tensors);
    for (uint64_t i = 0; i < n_tensors; ++i) {
        auto & t = tensors[i];
        t.name = read_str(fin);
        uint32_t n_dims = read_pod<uint32_t>(fin);
        t.dims.resize(n_dims);
        t.n_elems = 1;
        for (uint32_t d = 0; d < n_dims; ++d) {
            t.dims[d] = read_pod<uint64_t>(fin);
            t.n_elems *= t.dims[d];
        }
        t.orig_type = read_pod<uint32_t>(fin);
        t.orig_offset = read_pod<uint64_t>(fin);
        t.new_type = (t.orig_type == GGML_TYPE_TQ1_0) ? target_type : t.orig_type;
    }
    const uint64_t header_end_pos = static_cast<uint64_t>(fin.tellg());
    const uint64_t orig_data_start = align_up(header_end_pos, alignment);

    // Compute exact original byte spans by sorting tensor indices by orig_offset.
    std::vector<size_t> order(n_tensors);
    for (size_t i = 0; i < n_tensors; ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        return tensors[a].orig_offset < tensors[b].orig_offset;
    });
    for (size_t k = 0; k < n_tensors; ++k) {
        auto & t = tensors[order[k]];
        uint64_t next_off = (k + 1 < n_tensors)
            ? tensors[order[k + 1]].orig_offset
            : (file_size - orig_data_start);
        t.orig_span = next_off - t.orig_offset;
    }

    // Assign new aligned offsets in original file order.
    uint64_t cur_off = 0;
    size_t repacked_count = 0;
    uint64_t repacked_blocks_total = 0;
    for (size_t k = 0; k < n_tensors; ++k) {
        auto & t = tensors[order[k]];
        t.new_offset = cur_off;
        if (t.orig_type == GGML_TYPE_TQ1_0) {
            if (t.n_elems % QK_K != 0) {
                std::cerr << "TQ1_0 tensor " << t.name << " n_elems not divisible by 256\n";
                return 2;
            }
            uint64_t n_blocks = t.n_elems / QK_K;
            uint64_t expected_in = n_blocks * BLOCK_TQ1_0_BYTES;
            if (expected_in > t.orig_span) {
                std::cerr << "Span check failed for " << t.name << "\n";
                return 2;
            }
            t.new_nbytes = n_blocks * target_bytes_per_256;
            ++repacked_count;
            repacked_blocks_total += n_blocks;
        } else {
            t.new_nbytes = t.orig_span;
        }
        cur_off = align_up(cur_off + t.new_nbytes, alignment);
    }

    std::cout << "Parsed GGUF v" << version << ": " << n_tensors << " tensors ("
              << repacked_count << " TQ1_0 -> " << mode << "), alignment=" << alignment
              << ", est output=" << (static_cast<double>(orig_data_start + cur_off) / (1024.0 * 1024.0 * 1024.0))
              << " GiB\n" << std::flush;

    // Read raw [0..kv_end_pos] verbatim
    std::vector<char> kv_buf(kv_end_pos);
    fin.seekg(0, std::ios::beg);
    fin.read(kv_buf.data(), static_cast<std::streamsize>(kv_end_pos));

    std::ofstream fout(out_path, std::ios::binary | std::ios::trunc);
    if (!fout) {
        std::cerr << "Failed to open output: " << out_path << "\n";
        return 2;
    }
    fout.write(kv_buf.data(), static_cast<std::streamsize>(kv_end_pos));

    // Write updated tensor table in original index order
    for (uint64_t i = 0; i < n_tensors; ++i) {
        const auto & t = tensors[i];
        uint64_t nlen = t.name.size();
        fout.write(reinterpret_cast<const char *>(&nlen), 8);
        fout.write(t.name.data(), static_cast<std::streamsize>(nlen));
        uint32_t nd = static_cast<uint32_t>(t.dims.size());
        fout.write(reinterpret_cast<const char *>(&nd), 4);
        for (uint64_t d : t.dims) fout.write(reinterpret_cast<const char *>(&d), 8);
        fout.write(reinterpret_cast<const char *>(&t.new_type), 4);
        fout.write(reinterpret_cast<const char *>(&t.new_offset), 8);
    }

    const uint64_t out_header_end = static_cast<uint64_t>(fout.tellp());
    const uint64_t out_data_start = align_up(out_header_end, alignment);
    if (out_data_start > out_header_end) {
        std::vector<char> pad(out_data_start - out_header_end, 0);
        fout.write(pad.data(), static_cast<std::streamsize>(pad.size()));
    }

    // Stream tensor payloads in sorted offset order
    constexpr size_t CHUNK_BLOCKS = 65536; // ~3.5 MiB input / 4.7–9.4 MiB output
    std::vector<uint8_t> in_buf(CHUNK_BLOCKS * BLOCK_TQ1_0_BYTES);
    std::vector<uint8_t> out_buf(CHUNK_BLOCKS * target_bytes_per_256);
    std::vector<char> copy_buf(8 * 1024 * 1024);

    for (size_t k = 0; k < n_tensors; ++k) {
        const auto & t = tensors[order[k]];
        const uint64_t expected_pos = out_data_start + t.new_offset;
        const uint64_t now_pos = static_cast<uint64_t>(fout.tellp());
        if (expected_pos > now_pos) {
            std::vector<char> pad(expected_pos - now_pos, 0);
            fout.write(pad.data(), static_cast<std::streamsize>(pad.size()));
        } else if (expected_pos != now_pos) {
            std::cerr << "Alignment bug on " << t.name << "\n";
            return 2;
        }

        fin.seekg(static_cast<std::streamoff>(orig_data_start + t.orig_offset), std::ios::beg);
        if (t.orig_type == GGML_TYPE_TQ1_0) {
            uint64_t rem_blocks = t.n_elems / QK_K;
            while (rem_blocks > 0) {
                size_t nb = static_cast<size_t>(std::min<uint64_t>(rem_blocks, CHUNK_BLOCKS));
                fin.read(reinterpret_cast<char *>(in_buf.data()), static_cast<std::streamsize>(nb * BLOCK_TQ1_0_BYTES));
                if (!fin) { std::cerr << "Read error on " << t.name << "\n"; return 2; }
                if (mode == "q2_0") {
                    for (size_t b = 0; b < nb; ++b) {
                        pack_q2_0_from_tq1_0(in_buf.data() + b * BLOCK_TQ1_0_BYTES,
                                             out_buf.data() + b * (4 * BLOCK_Q2_0_BYTES));
                    }
                } else {
                    for (size_t b = 0; b < nb; ++b) {
                        pack_q4_0_from_tq1_0(in_buf.data() + b * BLOCK_TQ1_0_BYTES,
                                             out_buf.data() + b * (8 * BLOCK_Q4_0_BYTES));
                    }
                }
                fout.write(reinterpret_cast<const char *>(out_buf.data()),
                           static_cast<std::streamsize>(nb * target_bytes_per_256));
                rem_blocks -= nb;
            }
        } else {
            uint64_t rem = t.orig_span;
            while (rem > 0) {
                size_t n = static_cast<size_t>(std::min<uint64_t>(rem, copy_buf.size()));
                fin.read(copy_buf.data(), static_cast<std::streamsize>(n));
                if (!fin) { std::cerr << "Read error copying " << t.name << "\n"; return 2; }
                fout.write(copy_buf.data(), static_cast<std::streamsize>(n));
                rem -= n;
            }
        }
    }

    fout.flush();
    if (!fout) {
        std::cerr << "Write error flushing output\n";
        return 2;
    }
    const uint64_t final_size = static_cast<uint64_t>(fout.tellp());
    std::cout << "DONE: wrote " << out_path << " ("
              << (static_cast<double>(final_size) / (1024.0 * 1024.0 * 1024.0))
              << " GiB, " << repacked_blocks_total << " TQ1_0 blocks losslessly repacked to " << mode << ")\n";
    return 0;
}
