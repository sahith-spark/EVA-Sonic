#pragma once
#ifdef _WIN32
#ifdef EVA_BUILD
#define EVA_API __declspec(dllexport)
#else
#define EVA_API __declspec(dllimport)
#endif
#else
#define EVA_API __attribute__((visibility("default")))
#endif
#ifdef __cplusplus
extern "C" {
#endif
// 44100 Hz stereo float32, interleaved. Each call consumes and produces 256 frames.
// Output order per frame: vocals L,R, drums L,R, bass L,R, guitar L,R, piano L,R, other L,R.
// Initial output latency is 768 samples. The caller must flush with 3 zero hops.
EVA_API void* eva_create(const char* weights_path);
EVA_API int eva_process(void* ctx, const float* stereo512, float* stems3072);
EVA_API void eva_reset(void* ctx);
EVA_API void eva_destroy(void* ctx);
#ifdef __cplusplus
}
#endif
