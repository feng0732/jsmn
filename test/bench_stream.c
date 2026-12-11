/* Benchmark and correctness harness for incremental (chunked) parsing.
 *
 * Correctness: parses a set of JSON inputs (valid, escaped, invalid) both
 * in one shot and by feeding the input in chunks of every size from 1 to
 * the input length (growing-length continuation, the classic jsmn streaming
 * pattern). The final return code and every token's type/start/end/size
 * must be identical.
 *
 * Performance: times one-shot parsing vs 4 KiB-chunk continuation for
 *   - a 4 MiB JSON string
 *   - an array of many short tokens
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define JSMN_STATIC
#include "jsmn.h"

#define CHECK(cond)                                                        \
  do {                                                                     \
    if (!(cond)) {                                                         \
      printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);               \
      exit(1);                                                             \
    }                                                                      \
  } while (0)

static double now_sec(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

/* Parse js[0..len) in one shot. */
static int parse_full(const char *js, size_t len, jsmntok_t *toks,
                      unsigned int ntoks) {
  jsmn_parser p;
  jsmn_init(&p);
  return jsmn_parse(&p, js, len, toks, ntoks);
}

/* Parse js[0..len) by extending the fed length by chunk bytes per call. */
static int parse_chunked(const char *js, size_t len, size_t chunk,
                         jsmntok_t *toks, unsigned int ntoks) {
  jsmn_parser p;
  size_t fed = 0;
  int r = JSMN_ERROR_PART;
  jsmn_init(&p);
  while (fed < len) {
    fed += chunk;
    if (fed > len) {
      fed = len;
    }
    r = jsmn_parse(&p, js, fed, toks, ntoks);
    if (r < 0 && r != JSMN_ERROR_PART) {
      /* terminated early (hard error) */
      return r;
    }
  }
  return r;
}

static void compare_tokens(const jsmntok_t *a, const jsmntok_t *b, int n) {
  int i;
  for (i = 0; i < n; i++) {
    CHECK(a[i].type == b[i].type);
    CHECK(a[i].start == b[i].start);
    CHECK(a[i].end == b[i].end);
    CHECK(a[i].size == b[i].size);
  }
}

static void test_equivalence(const char *js) {
  size_t len = strlen(js);
  size_t chunk;
  jsmntok_t ref[64], cur[64];
  int rref = parse_full(js, len, ref, 64);
  for (chunk = 1; chunk <= len; chunk++) {
    int r;
    memset(cur, 0, sizeof(cur));
    r = parse_chunked(js, len, chunk, cur, 64);
    if (r != rref) {
      printf("chunk=%zu r=%d rref=%d js=%s\n", chunk, r, rref, js);
    }
    CHECK(r == rref);
    if (rref > 0) {
      compare_tokens(ref, cur, rref);
    }
  }
}

static void correctness(void) {
  static const char *cases[] = {
      "{\"x\": \"va\\\\ue\", \"y\": \"value y\"}",
      "\"plain\"",
      "\"esc \\\" \\\\ \\/ \\b \\f \\r \\n \\t end\"",
      "\"unicode \\u0280 \\uABcd \\uef09 tail\"",
      "\"split escape at every boundary \\u1234\"",
      /* invalid / partial inputs: final meaning must be preserved */
      "{\"a\":\"str\\uFFGFstr\"}",
      "{\"a\":\"str\\u@FfF\"}",
      "{{\"a\":[\"\\u028\"]}",
      "\"unterminated",
      "\"bad escape \\q\"",
      "\"truncated escape \\",
      "\"truncated unicode \\u12",
  };
#ifdef JSMN_STRICT
  /* Cases with primitives: chunked continuation of a primitive is only
   * defined in strict mode (non-strict mode ends a primitive at the buffer
   * boundary), mirroring test_partial_array in tests.c */
  static const char *cases_strict[] = {
      "[ 1, true, [123, \"hello\"]]",
      "{\"a\":1,\"b\":[2,3,{\"c\":\"d\"}],\"e\":null}",
      "  [ 1, true, [123, \"hello\"]]  ",
      "\"key 1\": 1234}",
      "{\"key 1\": 1234}}",
      "{\"key 1\": 1234",
  };
#endif
  size_t i;
  for (i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
    test_equivalence(cases[i]);
  }
#ifdef JSMN_STRICT
  for (i = 0; i < sizeof(cases_strict) / sizeof(cases_strict[0]); i++) {
    test_equivalence(cases_strict[i]);
  }
#endif
  printf("correctness: OK\n");
}

int main(void) {
  const size_t slen = 4u * 1024 * 1024; /* 4 MiB string payload */
  char *js;
  jsmntok_t toks[8];
  double t0, t_full, t_chunk;
  int r;

  correctness();

  /* --- 4 MiB JSON string --- */
  js = malloc(slen + 4);
  js[0] = '[';
  js[1] = '"';
  memset(js + 2, 'a', slen);
  /* sprinkle some escapes to keep them in the hot path too */
  js[2 + slen / 3] = '\\';
  js[2 + slen / 3 + 1] = 'n';
  js[2 + 2 * (slen / 3)] = '\\';
  js[2 + 2 * (slen / 3) + 1] = 'u';
  js[2 + 2 * (slen / 3) + 2] = '0';
  js[2 + 2 * (slen / 3) + 3] = '0';
  js[2 + 2 * (slen / 3) + 4] = '4';
  js[2 + 2 * (slen / 3) + 5] = '1';
  js[slen + 2 - 1] = 'a';
  js[slen + 2] = '"';
  js[slen + 3] = ']';
  {
    size_t total = slen + 4;
    t0 = now_sec();
    r = parse_full(js, total, toks, 8);
    t_full = now_sec() - t0;
    CHECK(r == 2);
    CHECK(toks[1].start == 2 && toks[1].end == (int)(slen + 2));

    t0 = now_sec();
    r = parse_chunked(js, total, 4096, toks, 8);
    t_chunk = now_sec() - t0;
    CHECK(r == 2);
    CHECK(toks[1].start == 2 && toks[1].end == (int)(slen + 2));
    printf("4 MiB string:   full %.4f s   4KiB-chunked %.4f s   ratio %.1fx\n",
           t_full, t_chunk, t_chunk / t_full);
  }
  free(js);

  /* --- array of many short tokens --- */
  {
    const unsigned int n = 1000000; /* 1M small numbers */
    size_t cap = n * 3 + 16, len = 0;
    jsmntok_t *many = malloc((n + 1) * sizeof(jsmntok_t));
    unsigned int i;
    js = malloc(cap);
    js[len++] = '[';
    for (i = 0; i < n; i++) {
      js[len++] = (char)('0' + (i % 10));
      js[len++] = ',';
    }
    js[len - 1] = ']';

    t0 = now_sec();
    r = parse_full(js, len, many, n + 1);
    t_full = now_sec() - t0;
    CHECK(r == (int)(n + 1));

    t0 = now_sec();
    r = parse_chunked(js, len, 4096, many, n + 1);
    t_chunk = now_sec() - t0;
    CHECK(r == (int)(n + 1));
    printf("1M-token array: full %.4f s   4KiB-chunked %.4f s   ratio %.2fx\n",
           t_full, t_chunk, t_chunk / t_full);
    free(js);
    free(many);
  }

  return 0;
}
