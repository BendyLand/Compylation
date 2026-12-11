#ifndef COMPYLATION_RT_H
#define COMPYLATION_RT_H

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Contiguous 64-bit-slot dynamic array backing Python `list[T]`.
 * Because `data` is a contiguous buffer of 8-byte elements (`int64_t`, `double`, or `void*`),
 * `comp_list_data(lst)` can be passed directly to standard C functions expecting
 * `int64_t*`, `double*`, or `const char**` with zero marshaling or copying.
 */
typedef struct {
    int64_t len;
    int64_t cap;
    uint64_t *data;
} CompList;

/* List lifecycle & operations */
CompList *comp_list_new(int64_t initial_cap);
int64_t comp_list_len(const CompList *lst);
void *comp_list_data(const CompList *lst);

void comp_list_append_i64(CompList *lst, int64_t v);
void comp_list_append_f64(CompList *lst, double v);
void comp_list_append_ptr(CompList *lst, void *v);

int64_t comp_list_get_i64(const CompList *lst, int64_t idx);
double comp_list_get_f64(const CompList *lst, int64_t idx);
void *comp_list_get_ptr(const CompList *lst, int64_t idx);

void comp_list_set_i64(CompList *lst, int64_t idx, int64_t v);
void comp_list_set_f64(CompList *lst, int64_t idx, double v);
void comp_list_set_ptr(CompList *lst, int64_t idx, void *v);

int64_t comp_list_pop_i64(CompList *lst);
double comp_list_pop_f64(CompList *lst);
void *comp_list_pop_ptr(CompList *lst);

CompList *comp_list_concat(const CompList *a, const CompList *b);
CompList *comp_list_repeat(const CompList *lst, int64_t times);

bool comp_list_contains_i64(const CompList *lst, int64_t needle);
bool comp_list_contains_f64(const CompList *lst, double needle);
bool comp_list_contains_str(const CompList *lst, const char *needle);

/* String operations */
int64_t comp_str_len(const char *s);
const char *comp_str_concat(const char *a, const char *b);
const char *comp_str_repeat(const char *s, int64_t times);
const char *comp_str_get(const char *s, int64_t idx);
bool comp_str_eq(const char *a, const char *b);
int64_t comp_str_cmp(const char *a, const char *b);
bool comp_str_contains(const char *haystack, const char *needle);

const char *comp_fmt_i64(int64_t v, const char *spec);
const char *comp_fmt_f64(double v, const char *spec);
const char *comp_fmt_bool(bool v);
const char *comp_fmt_str(const char *s, const char *spec);

int64_t comp_str_to_i64(const char *s);
double comp_str_to_f64(const char *s);
int64_t comp_ord(const char *s);
const char *comp_chr(int64_t code);

/* Python-faithful numeric helpers */
int64_t comp_floordiv_i64(int64_t a, int64_t b);
int64_t comp_mod_i64(int64_t a, int64_t b);
int64_t comp_pow_i64(int64_t base, int64_t exp);
double comp_floordiv_f64(double a, double b);
double comp_mod_f64(double a, double b);

/* Print helpers */
void comp_print_i64(int64_t v);
void comp_print_f64(double v);
void comp_print_bool(bool v);
void comp_print_str(const char *s);
void comp_print_list_i64(const CompList *lst);
void comp_print_list_f64(const CompList *lst);
void comp_print_list_bool(const CompList *lst);
void comp_print_list_str(const CompList *lst);
void comp_print_space(void);
void comp_print_newline(void);

#ifdef __cplusplus
}
#endif

#endif /* COMPYLATION_RT_H */
