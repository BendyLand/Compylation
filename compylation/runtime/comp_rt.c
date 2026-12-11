#include "comp_rt.h"

#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void comp_panic(const char *msg) {
    fprintf(stderr, "Compylation RuntimeError: %s\n", msg);
    exit(1);
}

static uint64_t pack_f64(double v) {
    uint64_t bits;
    memcpy(&bits, &v, sizeof(bits));
    return bits;
}

static double unpack_f64(uint64_t bits) {
    double v;
    memcpy(&v, &bits, sizeof(v));
    return v;
}

/* --- List Operations --- */

CompList *comp_list_new(int64_t initial_cap) {
    CompList *lst = (CompList *)malloc(sizeof(CompList));
    if (!lst) comp_panic("out of memory allocating list");
    int64_t cap = initial_cap > 4 ? initial_cap : 4;
    lst->len = 0;
    lst->cap = cap;
    lst->data = (uint64_t *)calloc((size_t)cap, sizeof(uint64_t));
    if (!lst->data) comp_panic("out of memory allocating list buffer");
    return lst;
}

int64_t comp_list_len(const CompList *lst) {
    return lst ? lst->len : 0;
}

void *comp_list_data(const CompList *lst) {
    return lst ? (void *)lst->data : NULL;
}

static void comp_list_reserve(CompList *lst, int64_t needed) {
    if (needed <= lst->cap) return;
    int64_t new_cap = lst->cap * 2;
    if (new_cap < needed) new_cap = needed;
    uint64_t *new_data = (uint64_t *)realloc(lst->data, (size_t)new_cap * sizeof(uint64_t));
    if (!new_data) comp_panic("out of memory growing list");
    lst->data = new_data;
    lst->cap = new_cap;
}

static int64_t resolve_index(int64_t len, int64_t idx) {
    int64_t actual = idx < 0 ? (len + idx) : idx;
    if (actual < 0 || actual >= len) {
        fprintf(stderr, "Compylation IndexError: list index %" PRId64 " out of range (len=%" PRId64 ")\n", idx, len);
        exit(1);
    }
    return actual;
}

void comp_list_append_i64(CompList *lst, int64_t v) {
    comp_list_reserve(lst, lst->len + 1);
    lst->data[lst->len++] = (uint64_t)v;
}

void comp_list_append_f64(CompList *lst, double v) {
    comp_list_reserve(lst, lst->len + 1);
    lst->data[lst->len++] = pack_f64(v);
}

void comp_list_append_ptr(CompList *lst, void *v) {
    comp_list_reserve(lst, lst->len + 1);
    lst->data[lst->len++] = (uint64_t)(uintptr_t)v;
}

int64_t comp_list_get_i64(const CompList *lst, int64_t idx) {
    return (int64_t)lst->data[resolve_index(lst->len, idx)];
}

double comp_list_get_f64(const CompList *lst, int64_t idx) {
    return unpack_f64(lst->data[resolve_index(lst->len, idx)]);
}

void *comp_list_get_ptr(const CompList *lst, int64_t idx) {
    return (void *)(uintptr_t)lst->data[resolve_index(lst->len, idx)];
}

void comp_list_set_i64(CompList *lst, int64_t idx, int64_t v) {
    lst->data[resolve_index(lst->len, idx)] = (uint64_t)v;
}

void comp_list_set_f64(CompList *lst, int64_t idx, double v) {
    lst->data[resolve_index(lst->len, idx)] = pack_f64(v);
}

void comp_list_set_ptr(CompList *lst, int64_t idx, void *v) {
    lst->data[resolve_index(lst->len, idx)] = (uint64_t)(uintptr_t)v;
}

int64_t comp_list_pop_i64(CompList *lst) {
    if (lst->len <= 0) comp_panic("pop from empty list");
    return (int64_t)lst->data[--lst->len];
}

double comp_list_pop_f64(CompList *lst) {
    if (lst->len <= 0) comp_panic("pop from empty list");
    return unpack_f64(lst->data[--lst->len]);
}

void *comp_list_pop_ptr(CompList *lst) {
    if (lst->len <= 0) comp_panic("pop from empty list");
    return (void *)(uintptr_t)lst->data[--lst->len];
}

CompList *comp_list_concat(const CompList *a, const CompList *b) {
    int64_t total = a->len + b->len;
    CompList *out = comp_list_new(total);
    if (a->len > 0) memcpy(out->data, a->data, (size_t)a->len * sizeof(uint64_t));
    if (b->len > 0) memcpy(out->data + a->len, b->data, (size_t)b->len * sizeof(uint64_t));
    out->len = total;
    return out;
}

CompList *comp_list_repeat(const CompList *lst, int64_t times) {
    if (times <= 0 || lst->len == 0) return comp_list_new(4);
    int64_t total = lst->len * times;
    CompList *out = comp_list_new(total);
    for (int64_t t = 0; t < times; t++) {
        memcpy(out->data + (t * lst->len), lst->data, (size_t)lst->len * sizeof(uint64_t));
    }
    out->len = total;
    return out;
}

bool comp_list_contains_i64(const CompList *lst, int64_t needle) {
    for (int64_t i = 0; i < lst->len; i++) {
        if ((int64_t)lst->data[i] == needle) return true;
    }
    return false;
}

bool comp_list_contains_f64(const CompList *lst, double needle) {
    for (int64_t i = 0; i < lst->len; i++) {
        if (unpack_f64(lst->data[i]) == needle) return true;
    }
    return false;
}

bool comp_list_contains_str(const CompList *lst, const char *needle) {
    for (int64_t i = 0; i < lst->len; i++) {
        const char *item = (const char *)(uintptr_t)lst->data[i];
        if (comp_str_eq(item, needle)) return true;
    }
    return false;
}

/* --- String Operations --- */

int64_t comp_str_len(const char *s) {
    return s ? (int64_t)strlen(s) : 0;
}

const char *comp_str_concat(const char *a, const char *b) {
    size_t la = a ? strlen(a) : 0;
    size_t lb = b ? strlen(b) : 0;
    char *out = (char *)malloc(la + lb + 1);
    if (!out) comp_panic("out of memory in string concat");
    if (la) memcpy(out, a, la);
    if (lb) memcpy(out + la, b, lb);
    out[la + lb] = '\0';
    return out;
}

const char *comp_str_repeat(const char *s, int64_t times) {
    if (!s || times <= 0) {
        char *empty = (char *)malloc(1);
        empty[0] = '\0';
        return empty;
    }
    size_t ls = strlen(s);
    size_t total = ls * (size_t)times;
    char *out = (char *)malloc(total + 1);
    if (!out) comp_panic("out of memory in string repeat");
    for (int64_t i = 0; i < times; i++) {
        memcpy(out + (size_t)i * ls, s, ls);
    }
    out[total] = '\0';
    return out;
}

const char *comp_str_get(const char *s, int64_t idx) {
    int64_t len = comp_str_len(s);
    int64_t actual = resolve_index(len, idx);
    char *out = (char *)malloc(2);
    out[0] = s[actual];
    out[1] = '\0';
    return out;
}

bool comp_str_eq(const char *a, const char *b) {
    if (a == b) return true;
    if (!a || !b) return false;
    return strcmp(a, b) == 0;
}

int64_t comp_str_cmp(const char *a, const char *b) {
    if (!a) a = "";
    if (!b) b = "";
    return (int64_t)strcmp(a, b);
}

bool comp_str_contains(const char *haystack, const char *needle) {
    if (!haystack || !needle) return false;
    return strstr(haystack, needle) != NULL;
}

static void format_python_float(char *buf, size_t buf_sz, double v) {
    snprintf(buf, buf_sz, "%.12g", v);
    /* Python prints whole floats with a trailing `.0` (e.g. `5.0`, not `5`) */
    bool has_dot_or_alpha = false;
    for (size_t i = 0; buf[i] != '\0'; i++) {
        char c = buf[i];
        if (c == '.' || c == 'e' || c == 'E' || c == 'n' || c == 'i') {
            has_dot_or_alpha = true;
            break;
        }
    }
    if (!has_dot_or_alpha) {
        size_t cur = strlen(buf);
        if (cur + 2 < buf_sz) {
            buf[cur] = '.';
            buf[cur + 1] = '0';
            buf[cur + 2] = '\0';
        }
    }
}

const char *comp_fmt_i64(int64_t v, const char *spec) {
    char buf[128];
    if (!spec || spec[0] == '\0') {
        snprintf(buf, sizeof(buf), "%" PRId64, v);
    } else {
        char cfmt[64];
        size_t slen = strlen(spec);
        char conv = spec[slen - 1];
        if (conv == 'x' || conv == 'X' || conv == 'o') {
            snprintf(cfmt, sizeof(cfmt), "%%%.*sll%c", (int)(slen - 1), spec, conv);
        } else if (conv == 'd' || conv == 'i') {
            snprintf(cfmt, sizeof(cfmt), "%%%.*slld", (int)(slen - 1), spec);
        } else {
            snprintf(cfmt, sizeof(cfmt), "%%%slld", spec);
        }
        snprintf(buf, sizeof(buf), cfmt, (long long)v);
    }
    char *out = (char *)malloc(strlen(buf) + 1);
    strcpy(out, buf);
    return out;
}

const char *comp_fmt_f64(double v, const char *spec) {
    char buf[128];
    if (!spec || spec[0] == '\0') {
        format_python_float(buf, sizeof(buf), v);
    } else {
        char cfmt[64];
        size_t slen = strlen(spec);
        char conv = spec[slen - 1];
        if (conv == 'f' || conv == 'F' || conv == 'e' || conv == 'E' || conv == 'g' || conv == 'G') {
            snprintf(cfmt, sizeof(cfmt), "%%%s", spec);
        } else {
            snprintf(cfmt, sizeof(cfmt), "%%%sg", spec);
        }
        snprintf(buf, sizeof(buf), cfmt, v);
    }
    char *out = (char *)malloc(strlen(buf) + 1);
    strcpy(out, buf);
    return out;
}

const char *comp_fmt_bool(bool v) {
    return v ? "True" : "False";
}

const char *comp_fmt_str(const char *s, const char *spec) {
    if (!s) s = "";
    if (!spec || spec[0] == '\0') return s;
    char cfmt[64];
    snprintf(cfmt, sizeof(cfmt), "%%%ss", spec);
    char buf[512];
    snprintf(buf, sizeof(buf), cfmt, s);
    char *out = (char *)malloc(strlen(buf) + 1);
    strcpy(out, buf);
    return out;
}

int64_t comp_str_to_i64(const char *s) {
    if (!s) comp_panic("int() argument is NULL");
    char *end = NULL;
    long long v = strtoll(s, &end, 10);
    return (int64_t)v;
}

double comp_str_to_f64(const char *s) {
    if (!s) comp_panic("float() argument is NULL");
    char *end = NULL;
    return strtod(s, &end);
}

int64_t comp_ord(const char *s) {
    if (!s || s[0] == '\0') comp_panic("ord() expected non-empty string");
    return (int64_t)(unsigned char)s[0];
}

const char *comp_chr(int64_t code) {
    char *out = (char *)malloc(2);
    out[0] = (char)(code & 0xFF);
    out[1] = '\0';
    return out;
}

/* --- Python-Faithful Arithmetic Helpers --- */

int64_t comp_floordiv_i64(int64_t a, int64_t b) {
    if (b == 0) comp_panic("integer division or modulo by zero");
    int64_t q = a / b;
    int64_t r = a % b;
    if ((r != 0) && ((r < 0) != (b < 0))) {
        q -= 1;
    }
    return q;
}

int64_t comp_mod_i64(int64_t a, int64_t b) {
    if (b == 0) comp_panic("integer modulo by zero");
    int64_t r = a % b;
    if ((r != 0) && ((r < 0) != (b < 0))) {
        r += b;
    }
    return r;
}

int64_t comp_pow_i64(int64_t base, int64_t exp) {
    if (exp < 0) return 0;
    int64_t result = 1;
    int64_t cur = base;
    int64_t e = exp;
    while (e > 0) {
        if (e & 1) result *= cur;
        cur *= cur;
        e >>= 1;
    }
    return result;
}

double comp_floordiv_f64(double a, double b) {
    if (b == 0.0) comp_panic("float floor division by zero");
    return floor(a / b);
}

double comp_mod_f64(double a, double b) {
    if (b == 0.0) comp_panic("float modulo by zero");
    double r = fmod(a, b);
    if (r != 0.0 && ((r < 0.0) != (b < 0.0))) {
        r += b;
    }
    return r;
}

/* --- Print Helpers --- */

void comp_print_i64(int64_t v) {
    printf("%" PRId64, v);
}

void comp_print_f64(double v) {
    char buf[128];
    format_python_float(buf, sizeof(buf), v);
    fputs(buf, stdout);
}

void comp_print_bool(bool v) {
    fputs(v ? "True" : "False", stdout);
}

void comp_print_str(const char *s) {
    fputs(s ? s : "", stdout);
}

void comp_print_list_i64(const CompList *lst) {
    fputc('[', stdout);
    for (int64_t i = 0; i < lst->len; i++) {
        if (i > 0) fputs(", ", stdout);
        printf("%" PRId64, (int64_t)lst->data[i]);
    }
    fputc(']', stdout);
}

void comp_print_list_f64(const CompList *lst) {
    fputc('[', stdout);
    for (int64_t i = 0; i < lst->len; i++) {
        if (i > 0) fputs(", ", stdout);
        comp_print_f64(unpack_f64(lst->data[i]));
    }
    fputc(']', stdout);
}

void comp_print_list_bool(const CompList *lst) {
    fputc('[', stdout);
    for (int64_t i = 0; i < lst->len; i++) {
        if (i > 0) fputs(", ", stdout);
        fputs(lst->data[i] ? "True" : "False", stdout);
    }
    fputc(']', stdout);
}

void comp_print_list_str(const CompList *lst) {
    fputc('[', stdout);
    for (int64_t i = 0; i < lst->len; i++) {
        if (i > 0) fputs(", ", stdout);
        const char *s = (const char *)(uintptr_t)lst->data[i];
        fprintf(stdout, "'%s'", s ? s : "");
    }
    fputc(']', stdout);
}

void comp_print_space(void) {
    fputc(' ', stdout);
}

void comp_print_newline(void) {
    fputc('\n', stdout);
}
