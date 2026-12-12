// Shared helpers for the real-layer tests: read a Track A test case, read a schedule bit table,
// pack 4-bit activations, and compute the integer reference.
#ifndef LAYER_IO_HPP
#define LAYER_IO_HPP
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

static inline std::string slurp(const std::string &p) {
    std::ifstream f(p, std::ios::binary);
    if (!f) { std::cerr << "cannot open " << p << std::endl; exit(2); }
    std::stringstream s; s << f.rdbuf(); return s.str();
}
template <typename T> static inline std::vector<T> read_bin(const std::string &p, size_t n) {
    std::string s = slurp(p);
    if (s.size() != n * sizeof(T)) { std::cerr << p << ": expected " << n * sizeof(T) << " bytes, got " << s.size() << std::endl; exit(2); }
    std::vector<T> v(n); std::copy(s.begin(), s.end(), (char *)v.data()); return v;
}
// Minimal JSON readers for the fixed layouts written by the notebook (not a general parser).
static inline size_t key_pos(const std::string &j, const std::string &key) {
    size_t p = j.find("\"" + key + "\":");
    if (p == std::string::npos) { std::cerr << "json: missing key " << key << std::endl; exit(2); }
    return p + key.size() + 3;
}
static inline double json_num(const std::string &j, const std::string &key) { return strtod(j.c_str() + key_pos(j, key), nullptr); }
static inline bool json_arr(const std::string &j, const std::string &key, std::vector<double> &out) {
    size_t p = key_pos(j, key);
    while (j[p] == ' ') p++;
    if (j[p] != '[') return false;                       // null
    const char *c = j.c_str() + p + 1;
    while (true) {
        char *e; double v = strtod(c, &e);
        if (e == c) break;
        out.push_back(v); c = e;
        while (*c == ',' || *c == ' ') c++;
        if (*c == ']') break;
    }
    return true;
}

// One test case: layer_tests/<layer>__b<bucket>__a<bits>/
struct LayerCase {
    int M, K, N, bits;
    double s_x; std::vector<double> s_w, bias; bool has_bias;
    std::vector<int8_t> A;      // M x K, one activation per byte (4-bit cases hold -8..7)
    std::vector<int8_t> B;      // K x N integer weights
    std::vector<float> Y;       // M x N PyTorch fake-quant output
};
static inline LayerCase load_case(const std::string &dir) {
    LayerCase c; std::string j = slurp(dir + "/meta.json");
    c.M = (int)json_num(j, "M"); c.K = (int)json_num(j, "K"); c.N = (int)json_num(j, "N"); c.bits = (int)json_num(j, "bits");
    c.s_x = json_num(j, "s_x"); json_arr(j, "s_w", c.s_w); c.has_bias = json_arr(j, "bias", c.bias);
    c.A = read_bin<int8_t>(dir + "/x_q.bin", (size_t)c.M * c.K);
    c.B = read_bin<int8_t>(dir + "/w_q.bin", (size_t)c.K * c.N);
    c.Y = read_bin<float>(dir + "/y_ref.bin", (size_t)c.M * c.N);
    return c;
}
static inline std::string case_dir(const std::string &root, const std::string &layer, int bucket, int bits) {
    return root + "/" + layer + "__b" + std::to_string(bucket) + "__a" + std::to_string(bits);
}

// Activation bits for (layer, bucket) from a Track A bit table: {"layer": [bits for bucket 0..9], ...}
static inline int schedule_bits(const std::string &sched_json, const std::string &layer, int bucket) {
    std::vector<double> v;
    if (!json_arr(sched_json, layer, v) || bucket >= (int)v.size()) { std::cerr << "schedule: no entry for " << layer << std::endl; exit(2); }
    return (int)v[bucket];
}

// Two 4-bit activations per byte: byte b = (a[2b] & 0xF) | (a[2b+1] << 4). Row length must be even.
static inline std::vector<int8_t> pack4(const std::vector<int8_t> &a) {
    std::vector<int8_t> p(a.size() / 2);
    for (size_t b = 0; b < p.size(); b++) p[b] = (int8_t)((a[2 * b] & 0xF) | (a[2 * b + 1] << 4));
    return p;
}

// Plain integer matrix product, the reference for every check.
static inline std::vector<int32_t> int_reference(const std::vector<int8_t> &A, const std::vector<int8_t> &B, int M, int K, int N) {
    std::vector<int32_t> ref((size_t)M * N, 0);
    for (int i = 0; i < M; i++)
        for (int k = 0; k < K; k++) {
            const int32_t a = A[(size_t)i * K + k];
            if (!a) continue;
            const int8_t *b = &B[(size_t)k * N]; int32_t *r = &ref[(size_t)i * N];
            for (int n = 0; n < N; n++) r[n] += a * (int32_t)b[n];
        }
    return ref;
}
#endif
