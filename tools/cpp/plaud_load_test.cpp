// Loads .plaud files the way the plugin should and checks them with libtorch:
//   1. torch::jit::load with extra_files, format and schema version check, the submodules;
//   2. load time and the first calls' times (synth.decode at one host buffer, prior.forward at 32 frames), then the
//      steady cost as a fraction of real time;
//   3. threads, on ONE loaded module: the prior on one thread while the synth decodes on another, compared bit for bit
//      with the same calls run one after the other. Both parts draw from libtorch's global generator, so the test uses
//      a window in which the flow prior integrates without drawing (short calls inside one chunk): the synth then gets
//      the same random numbers as when it runs alone, and any difference would be shared state. A prior that draws on
//      every call (discrete) gets the crash / finite test only. Then the unsafe case: two threads on one synth.
//   4. pairing: the synth of the first file driven by the prior of the second (when given), with the compatibility
//      check of PLAUD_MODEL_FORMAT.md section 6.
//
//   plaud_load_test FILE.plaud [OTHER.plaud] [reps=20] [intra_op_threads=1]
#include <torch/script.h>
#include <torch/torch.h>
#include <ATen/Parallel.h>
#include <ATen/CPUGeneratorImpl.h>
#include <chrono>
#include <cstdio>
#include <string>
#include <thread>
#include <vector>

using clk = std::chrono::steady_clock;
static double ms(clk::time_point a) { return std::chrono::duration<double, std::milli>(clk::now() - a).count(); }
static double maxdiff(const torch::Tensor& a, const torch::Tensor& b) {
  if (a.sizes() != b.sizes()) return 1e30;
  return (a - b).abs().max().item<double>();
}

// minimal JSON lookups, enough for a test (the plugin uses juce::JSON)
static std::string jstr(const std::string& js, const std::string& key, size_t from = 0) {
  auto p = js.find("\"" + key + "\"", from); if (p == std::string::npos) return "";
  p = js.find(':', p) + 1; while (js[p] == ' ') ++p;
  if (js[p] == '"') { auto e = js.find('"', p + 1); return js.substr(p + 1, e - p - 1); }
  auto e = js.find_first_of(",}\n", p); return js.substr(p, e - p);
}
static int jint(const std::string& js, const std::string& key, size_t from = 0) {
  auto s = jstr(js, key, from); return s.empty() || s == "null" ? -1 : std::stoi(s);
}

struct Plaud {
  torch::jit::Module m, synth, prior;
  std::string meta;
  bool has_prior = false;
  int controls = 0, hop = 0, channels = 0, prior_in = 0;
  std::string prior_kind;
};

static Plaud load(const std::string& path, double* load_ms) {
  torch::jit::ExtraFilesMap extra{{"model.json", ""}, {"terrain.json", ""}, {"terrain_preview.png", ""}};
  auto t = clk::now();
  Plaud p;
  p.m = torch::jit::load(path, torch::kCPU, extra);
  p.m.eval();
  if (load_ms) *load_ms = ms(t);
  p.meta = extra["model.json"];
  if (p.meta.empty()) throw std::runtime_error(path + ": no model.json, not a PLAUD model");
  if (jstr(p.meta, "format") != "plaud-model") throw std::runtime_error(path + ": format " + jstr(p.meta, "format"));
  int sv = jint(p.meta, "schema_version");
  if (sv > 1) throw std::runtime_error(path + ": schema " + std::to_string(sv) + " is newer than this player (1)");
  if (p.m.run_method("schema_version").toInt() != sv) throw std::runtime_error("schema_version() != model.json");
  p.synth = p.m.attr("synth").toModule();
  p.has_prior = p.m.run_method("has_prior").toBool();
  if (p.has_prior) p.prior = p.m.attr("prior").toModule();
  p.controls = jint(p.meta, "count", p.meta.find("\"controls\""));
  p.hop = jint(p.meta, "hop_samples", p.meta.find("\"audio\""));
  p.channels = jint(p.meta, "channels", p.meta.find("\"audio\""));
  if (p.has_prior) {
    auto at = p.meta.find("\"prior\": {");
    p.prior_in = jint(p.meta, "input_count", at);
    p.prior_kind = jstr(p.meta, "kind", at);
  }
  std::printf("%s: id %s, %d controls, hop %d, %d ch, prior %s (%d inputs), terrain.json %zu bytes, preview %zu bytes\n",
              path.c_str(), jstr(p.meta, "id").c_str(), p.controls, p.hop, p.channels,
              p.has_prior ? p.prior_kind.c_str() : "none", p.prior_in, extra["terrain.json"].size(),
              extra["terrain_preview.png"].size());
  return p;
}

// the prior's input at its defaults (prior.inputs[].default), the pad at (x, y)
static torch::Tensor prior_x(const Plaud& p, int frames, float x = 0.5f, float y = 0.5f) {
  auto t = torch::zeros({1, p.prior_in, frames});
  auto at = p.meta.find("\"inputs\": [");
  for (int i = 0; i < p.prior_in; ++i) {
    auto e = p.meta.find("\"index\": " + std::to_string(i), at);
    auto id = jstr(p.meta, "id", e);
    auto d = std::stod(jstr(p.meta, "default", e));
    if (id == "style_x" || id == "territory_x") d = x;
    if (id == "style_y" || id == "territory_y") d = y;
    t.index_put_({0, i}, d);
  }
  return t;
}

static std::vector<torch::Tensor> controls_seq(const Plaud& p, int calls, int frames, int seed) {
  torch::manual_seed(seed);
  std::vector<torch::Tensor> v;
  for (int k = 0; k < calls; ++k) {
    auto x = torch::rand({1, p.controls, frames});
    x.slice(1, 2, p.controls).mul_(2.0).sub_(1.0);       // learned controls around 0
    v.push_back(x);
  }
  return v;
}

static torch::Tensor run_synth(Plaud& p, const std::vector<torch::Tensor>& seq) {
  std::vector<torch::Tensor> out;
  for (auto& x : seq) out.push_back(p.synth.run_method("decode", x).toTensor());
  return torch::cat(out, -1);
}

static torch::Tensor run_prior(Plaud& p, int calls, int frames) {
  std::vector<torch::Tensor> out;
  for (int k = 0; k < calls; ++k) out.push_back(p.prior.forward({prior_x(p, frames, 0.3f + 0.01f * k, 0.6f)}).toTensor());
  return torch::cat(out, -1);
}

int main(int argc, char** argv) {
  if (argc < 2) { std::fprintf(stderr, "plaud_load_test FILE.plaud [OTHER.plaud] [reps] [threads]\n"); return 2; }
  std::string path = argv[1], other = argc > 2 && std::string(argv[2]).find(".plaud") != std::string::npos ? argv[2] : "";
  int ai = other.empty() ? 2 : 3;
  int reps = argc > ai ? std::atoi(argv[ai]) : 20, nthr = argc > ai + 1 ? std::atoi(argv[ai + 1]) : 1;
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  at::set_num_threads(nthr);
  std::printf("libtorch %s, intra-op threads %d\n", TORCH_VERSION, nthr);
  torch::NoGradGuard ng;
  int fails = 0;

  // 1-2. load, first calls, steady cost
  double lms = 0;
  Plaud p = load(path, &lms);
  std::printf("load %.0f ms\n", lms);
  int buf = 512 / p.hop > 0 ? 512 / p.hop : 1;                 // control frames in a 512-sample host buffer
  p.synth.run_method("reset");
  auto seq = controls_seq(p, 400, buf, 0);
  std::printf("synth.decode, %d frames (512 samples) per call, first calls:", buf);
  for (int k = 0; k < 5; ++k) { auto t = clk::now(); p.synth.run_method("decode", seq[k]); std::printf(" %.1f", ms(t)); }
  auto t = clk::now();
  for (int k = 5; k < 400; ++k) p.synth.run_method("decode", seq[k]);
  double dec_ms = ms(t) / 395.0, buf_ms = 1000.0 * buf * p.hop / 48000.0;
  std::printf(" ms; then %.3f ms per call = %.1f%% of real time\n", dec_ms, 100.0 * dec_ms / buf_ms);
  if (p.has_prior) {
    p.prior.run_method("reset");
    std::printf("prior.forward, 32 frames per call, first calls:");
    for (int k = 0; k < 5; ++k) { auto t1 = clk::now(); p.prior.forward({prior_x(p, 32)}); std::printf(" %.1f", ms(t1)); }
    auto t1 = clk::now();
    for (int k = 0; k < 60; ++k) p.prior.forward({prior_x(p, 32)});
    double pr_ms = ms(t1) / 60.0;
    std::printf(" ms; then %.2f ms per call = %.1f%% of real time\n", pr_ms, 100.0 * pr_ms / (1000.0 * 32 * p.hop / 48000.0));
  }

  // 3. threads on one loaded module
  if (p.has_prior) {
    bool exact = p.prior_kind == "flow";
    double worst_s = 0, worst_p = 0, overlap = 0, span = 0; int bad = 0;
    for (int r = 0; r < reps; ++r) {
      auto sseq = controls_seq(p, 40, buf, 100 + r);
      // solo: prime the prior (it draws here), then the synth alone, then the prior's 96 one-frame calls (no draws)
      Plaud a = load(path, nullptr);
      a.prior.run_method("reset"); a.synth.run_method("reset");
      torch::manual_seed(r); a.prior.forward({prior_x(a, 1)});
      torch::manual_seed(1000 + r);
      auto ys = run_synth(a, sseq);
      auto g0 = at::detail::getDefaultCPUGenerator().get_state();
      auto yp = run_prior(a, 96, 1);
      if (exact && !torch::equal(g0, at::detail::getDefaultCPUGenerator().get_state())) {
        std::printf("  the prior drew random numbers in the test window: the test is invalid\n"); ++bad;
      }
      // together: the same, the two on two threads at once, on one loaded module
      Plaud b = load(path, nullptr);
      b.prior.run_method("reset"); b.synth.run_method("reset");
      torch::manual_seed(r); b.prior.forward({prior_x(b, 1)});
      torch::manual_seed(1000 + r);
      torch::Tensor zs, zp;
      clk::time_point s0, s1, p0, p1;
      std::thread ts([&] { at::set_num_threads(nthr); torch::NoGradGuard g; s0 = clk::now(); zs = run_synth(b, sseq); s1 = clk::now(); });
      std::thread tp([&] { at::set_num_threads(nthr); torch::NoGradGuard g; p0 = clk::now(); zp = run_prior(b, 96, 1); p1 = clk::now(); });
      ts.join(); tp.join();
      overlap += std::chrono::duration<double, std::milli>(std::min(s1, p1) - std::max(s0, p0)).count();
      span += std::chrono::duration<double, std::milli>(std::max(s1, p1) - std::min(s0, p0)).count();
      if (!torch::isfinite(zs).all().item<bool>() || !torch::isfinite(zp).all().item<bool>()) ++bad;
      worst_s = std::max(worst_s, maxdiff(ys, zs)); worst_p = std::max(worst_p, maxdiff(yp, zp));
    }
    std::printf("threads, one module, synth || prior, %d runs (40 decodes of %d frames || 96 prior calls of 1 frame, inside one chunk; the two "
                "ran at the same time for %.0f%% of the wall time): synth max diff %.3g, prior max diff %.3g, non-finite runs %d%s\n",
                reps, buf, 100.0 * overlap / span, worst_s, worst_p, bad,
                exact ? "" : " (prior draws on every call: differences expected, not a test)");
    if (bad || (exact && (worst_s != 0.0 || worst_p != 0.0))) { ++fails; std::printf("  FAIL\n"); }
    // the unsafe case: two threads on one synth (it may crash the process: only with --unsafe as the last argument)
    double worst2 = 0;
    for (int r = 0; r < (std::string(argv[argc - 1]) == "--unsafe" ? 5 : 0); ++r) {
      auto s1 = controls_seq(p, 40, buf, 200 + r);
      Plaud a = load(path, nullptr); a.synth.run_method("reset");
      torch::manual_seed(7); auto y1 = run_synth(a, s1); auto y2 = run_synth(a, s1);
      Plaud b = load(path, nullptr); b.synth.run_method("reset");
      torch::manual_seed(7);
      torch::Tensor z1, z2;
      std::thread t1([&] { at::set_num_threads(nthr); torch::NoGradGuard g; z1 = run_synth(b, s1); });
      std::thread t2([&] { at::set_num_threads(nthr); torch::NoGradGuard g; z2 = run_synth(b, s1); });
      t1.join(); t2.join();
      worst2 = std::max(worst2, std::min(maxdiff(torch::cat({y1, y2}, -1), torch::cat({z1, z2}, -1)),
                                         maxdiff(torch::cat({y1, y2}, -1), torch::cat({z2, z1}, -1))));
    }
    if (std::string(argv[argc - 1]) == "--unsafe")
    std::printf("threads, one synth, two streams at once, 5 runs: max diff %.3g against one after the other%s\n", worst2,
                worst2 > 0 ? " (shared streaming state: not safe)" : "");
  }

  // 4. pairing: synth of FILE, prior of OTHER
  if (!other.empty()) {
    Plaud q = load(other, nullptr);
    auto sat = p.meta.find("\"controls\""), qat = q.meta.find("\"prior\": {");
    bool ok = q.has_prior && jint(q.meta, "output_count", qat) == p.controls && jint(q.meta, "hop_samples", qat) == p.hop;
    std::printf("pairing: synth %s + prior %s: %s\n", jstr(p.meta, "id").c_str(), jstr(q.meta, "id").c_str(),
                ok ? "compatible" : "refused (control count or rate differs)");
    if (ok) {
      p.synth.run_method("reset"); q.prior.run_method("reset"); torch::manual_seed(0);
      std::vector<torch::Tensor> out;
      for (int k = 0; k < 24; ++k) out.push_back(p.synth.run_method("decode", q.prior.forward({prior_x(q, 32)}).toTensor()).toTensor());
      auto y = torch::cat(out, -1);
      std::printf("  24 x 32 frames: output %s, rms %.4f, finite %d\n", c10::str(y.sizes()).c_str(),
                  y.pow(2).mean().sqrt().item<double>(), (int) torch::isfinite(y).all().item<bool>());
      (void) sat;
    }
  }
  std::printf(fails ? "FAILED\n" : "OK\n");
  return fails ? 1 : 0;
}
