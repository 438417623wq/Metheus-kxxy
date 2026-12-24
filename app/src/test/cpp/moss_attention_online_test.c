#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include "../../main/dsp/moss_attention_online.h"

static uint32_t rng = 0x7129a6d3u;
static float next_value(float lo, float hi) {
    rng = rng * 1664525u + 1013904223u;
    const float u = (float)(rng >> 8) / 16777216.0f;
    return lo + (hi - lo) * u;
}

static void test_exp(void) {
    for (int i = 0; i <= 8700; ++i) {
        const float x = -(float)i * 0.01f;
        const float got = moss_attention_exp2_nonpos(x), want = exp2f(x);
        if (fabsf(got - want) > 4.0e-6f * fmaxf(want, 1.0e-30f)) {
            fprintf(stderr, "exp test i=%d got=%.9g want=%.9g rel=%.9g\n", i, got, want,
                    fabsf(got - want) / fmaxf(want, 1.0e-30f));
            assert(0);
        }
    }
    assert(moss_attention_exp2_nonpos(0.0f) == 1.0f);
}

static void test_online_softmax(void) {
    enum { N = 4224 };
    float score[N], value[N];
    for (int i = 0; i < N; ++i) {
        score[i] = next_value(-18.0f, 12.0f);
        value[i] = next_value(-1.0f, 1.0f);
    }
    float ref_max = score[0];
    for (int i = 1; i < N; ++i) if (score[i] > ref_max) ref_max = score[i];
    double ref_sum = 0.0, ref_weighted = 0.0;
    for (int i = 0; i < N; ++i) {
            const double p = exp2((double)score[i] - ref_max);
        ref_sum += p;
        ref_weighted += p * value[i];
    }
    const double expected = ref_weighted / ref_sum;

    float run_max = 0.0f, run_sum = 0.0f, run_weighted = 0.0f;
    int first = 1;
    for (int begin = 0; begin < N;) {
        const int count = (begin * 37 % 181) + 1 < N - begin ? (begin * 37 % 181) + 1 : N - begin;
        float tile_max = score[begin];
        for (int i = 1; i < count; ++i) if (score[begin + i] > tile_max) tile_max = score[begin + i];
        float tile_sum = 0.0f, tile_weighted = 0.0f;
        for (int i = 0; i < count; ++i) {
            const float p = moss_attention_exp2_nonpos(score[begin + i] - tile_max);
            tile_sum += p;
            tile_weighted += p * value[begin + i];
        }
        float old_scale;
        const float tile_scale = moss_attention_online_weight(run_max, tile_max, first, &old_scale);
        run_sum = old_scale * run_sum + tile_scale * tile_sum;
        run_weighted = old_scale * run_weighted + tile_scale * tile_weighted;
        run_max = first || tile_max > run_max ? tile_max : run_max;
        first = 0;
        begin += count;
    }
    const double got = (double)run_weighted / run_sum;
    assert(fabs(got - expected) < 2.0e-5);
}

int main(void) {
    test_exp();
    test_online_softmax();
    puts("moss_attention_online_test OK");
    return 0;
}
