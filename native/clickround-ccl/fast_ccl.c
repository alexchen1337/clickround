#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#define CLICKROUND_API __declspec(dllexport)
#elif defined(__GNUC__) || defined(__clang__)
#define CLICKROUND_API __attribute__((visibility("default")))
#else
#define CLICKROUND_API
#endif

typedef struct {
    double x;
    double y;
    double confidence;
    double peak_probability;
    double bbox_xmin;
    double bbox_ymin;
    double bbox_xmax;
    double bbox_ymax;
    double area_ratio;
    double ambiguity;
    int32_t best_area;
    int32_t second_area;
} ClickroundCclOut;

typedef struct {
    int32_t *labels;
    size_t labels_cap;

    int32_t *uf_parent;
    int32_t *uf_aux;
    size_t uf_cap;

    int64_t *area;
    int64_t *sum_x;
    int64_t *sum_y;
    int32_t *min_x;
    int32_t *min_y;
    int32_t *max_x;
    int32_t *max_y;
    int64_t *first_idx;
    double *prob_sum;
    double *peak_prob;
    size_t comp_cap;
} CclScratch;

static void scratch_free(CclScratch *s) {
    free(s->labels);
    free(s->uf_parent);
    free(s->uf_aux);
    free(s->area);
    free(s->sum_x);
    free(s->sum_y);
    free(s->min_x);
    free(s->min_y);
    free(s->max_x);
    free(s->max_y);
    free(s->first_idx);
    free(s->prob_sum);
    free(s->peak_prob);
    memset(s, 0, sizeof(*s));
}

static int ensure_labels(CclScratch *s, size_t needed) {
    if (needed <= s->labels_cap) {
        return 0;
    }
    if (needed > SIZE_MAX / sizeof(int32_t)) {
        return -1;
    }
    int32_t *p = (int32_t *)realloc(s->labels, needed * sizeof(int32_t));
    if (!p) {
        return -1;
    }
    s->labels = p;
    s->labels_cap = needed;
    return 0;
}

static int ensure_uf(CclScratch *s, size_t needed) {
    if (needed <= s->uf_cap) {
        return 0;
    }
    size_t cap = s->uf_cap ? s->uf_cap : 1024u;
    while (cap < needed) {
        if (cap > SIZE_MAX / 2u) {
            cap = needed;
            break;
        }
        cap *= 2u;
    }
    if (cap > SIZE_MAX / sizeof(int32_t)) {
        return -1;
    }
    int32_t *p1 = (int32_t *)realloc(s->uf_parent, cap * sizeof(int32_t));
    if (!p1) {
        return -1;
    }
    s->uf_parent = p1;
    int32_t *p2 = (int32_t *)realloc(s->uf_aux, cap * sizeof(int32_t));
    if (!p2) {
        return -1;
    }
    s->uf_aux = p2;
    s->uf_cap = cap;
    return 0;
}

static int ensure_comps(CclScratch *s, size_t needed) {
    if (needed <= s->comp_cap) {
        return 0;
    }
    size_t cap = s->comp_cap ? s->comp_cap : 64u;
    while (cap < needed) {
        if (cap > SIZE_MAX / 2u) {
            cap = needed;
            break;
        }
        cap *= 2u;
    }
    if (cap > SIZE_MAX / sizeof(double) || cap > SIZE_MAX / sizeof(int64_t)) {
        return -1;
    }

    int64_t *i64;
    int32_t *i32;
    double *f64;

    i64 = (int64_t *)realloc(s->area, cap * sizeof(int64_t));
    if (!i64) return -1;
    s->area = i64;

    i64 = (int64_t *)realloc(s->sum_x, cap * sizeof(int64_t));
    if (!i64) return -1;
    s->sum_x = i64;

    i64 = (int64_t *)realloc(s->sum_y, cap * sizeof(int64_t));
    if (!i64) return -1;
    s->sum_y = i64;

    i32 = (int32_t *)realloc(s->min_x, cap * sizeof(int32_t));
    if (!i32) return -1;
    s->min_x = i32;

    i32 = (int32_t *)realloc(s->min_y, cap * sizeof(int32_t));
    if (!i32) return -1;
    s->min_y = i32;

    i32 = (int32_t *)realloc(s->max_x, cap * sizeof(int32_t));
    if (!i32) return -1;
    s->max_x = i32;

    i32 = (int32_t *)realloc(s->max_y, cap * sizeof(int32_t));
    if (!i32) return -1;
    s->max_y = i32;

    i64 = (int64_t *)realloc(s->first_idx, cap * sizeof(int64_t));
    if (!i64) return -1;
    s->first_idx = i64;

    f64 = (double *)realloc(s->prob_sum, cap * sizeof(double));
    if (!f64) return -1;
    s->prob_sum = f64;

    f64 = (double *)realloc(s->peak_prob, cap * sizeof(double));
    if (!f64) return -1;
    s->peak_prob = f64;

    s->comp_cap = cap;
    return 0;
}

static inline double stable_sigmoid_f64(double x) {
    if (x >= 0.0) {
        double xc = x > 500.0 ? 500.0 : x;
        return 1.0 / (1.0 + exp(-xc));
    }
    double xc = x < -500.0 ? -500.0 : x;
    double ex = exp(xc);
    return ex / (1.0 + ex);
}

static inline int pixel_is_fg(
    float v,
    double threshold,
    double logit_gate,
    int use_logit_gate
) {
    if (isnan(v)) {
        return 0;
    }
    if (threshold <= 0.0) {
        return 1;
    }
    double dv = (double)v;
    if (use_logit_gate && !(dv >= logit_gate)) {
        return 0;
    }
    return stable_sigmoid_f64(dv) >= threshold;
}

static inline float cell_max_f32(const float *cell, int rr) {
    float m0 = -INFINITY;
    float m1 = -INFINITY;
    float m2 = -INFINITY;
    float m3 = -INFINITY;
    float m4 = -INFINITY;
    float m5 = -INFINITY;
    float m6 = -INFINITY;
    float m7 = -INFINITY;
    int k = 0;
    for (; k + 8 <= rr; k += 8) {
        float v0 = cell[k + 0];
        float v1 = cell[k + 1];
        float v2 = cell[k + 2];
        float v3 = cell[k + 3];
        float v4 = cell[k + 4];
        float v5 = cell[k + 5];
        float v6 = cell[k + 6];
        float v7 = cell[k + 7];
        if (v0 > m0) m0 = v0;
        if (v1 > m1) m1 = v1;
        if (v2 > m2) m2 = v2;
        if (v3 > m3) m3 = v3;
        if (v4 > m4) m4 = v4;
        if (v5 > m5) m5 = v5;
        if (v6 > m6) m6 = v6;
        if (v7 > m7) m7 = v7;
    }
    for (; k < rr; ++k) {
        float v = cell[k];
        if (v > m0) {
            m0 = v;
        }
    }
    if (m1 > m0) m0 = m1;
    if (m3 > m2) m2 = m3;
    if (m5 > m4) m4 = m5;
    if (m7 > m6) m6 = m7;
    if (m2 > m0) m0 = m2;
    if (m6 > m4) m4 = m6;
    if (m4 > m0) m0 = m4;
    return m0;
}

static inline int32_t uf_find(int32_t *parent, int32_t x) {
    while (parent[x] != x) {
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    return x;
}

static inline int32_t uf_union(int32_t *parent, int32_t *rank, int32_t a, int32_t b) {
    int32_t ra = uf_find(parent, a);
    int32_t rb = uf_find(parent, b);
    if (ra == rb) {
        return ra;
    }
    if (rank[ra] < rank[rb]) {
        int32_t tmp = ra;
        ra = rb;
        rb = tmp;
    }
    parent[rb] = ra;
    if (rank[ra] == rank[rb]) {
        rank[ra] += 1;
    }
    return ra;
}

CLICKROUND_API int clickround_sparse_ccl_f32(
    const float *subpixel_logits,
    int h_grid,
    int w_grid,
    int r,
    double threshold,
    ClickroundCclOut *out
) {
    if (!subpixel_logits || !out || h_grid <= 0 || w_grid <= 0 || r <= 0) {
        return -1;
    }
    if ((int64_t)r > (int64_t)INT32_MAX / (int64_t)r) {
        return -1;
    }
    if ((int64_t)h_grid > (int64_t)INT32_MAX / (int64_t)r ||
        (int64_t)w_grid > (int64_t)INT32_MAX / (int64_t)r) {
        return -1;
    }
    const int64_t h_full = (int64_t)h_grid * (int64_t)r;
    const int64_t w_full = (int64_t)w_grid * (int64_t)r;
    if (h_full > (int64_t)INT32_MAX / w_full) {
        return -1;
    }
    const int rr = r * r;
    const size_t num_cells = (size_t)h_grid * (size_t)w_grid;

    if (isnan(threshold) || threshold > 1.0) {
        return 0;
    }

    double logit_gate = 0.0;
    int use_logit_gate = 0;
    float pass1_gate_f32 = 0.0f;
    if (threshold > 0.0 && threshold < 1.0) {
        double logit_thresh = log(threshold / (1.0 - threshold));
        logit_gate = logit_thresh - 1e-6;
        use_logit_gate = (threshold > 1e-200 && threshold < 1.0 - 1e-15);
        pass1_gate_f32 = nextafterf((float)logit_gate, -INFINITY);
    }

    int32_t stack_tiles[8192];
    int32_t stack_queue[4096];
    int32_t *tile_labels = stack_tiles;
    int32_t *bfs_queue = NULL;
    CclScratch scratch;
    memset(&scratch, 0, sizeof(scratch));
    int rc = 0;

    if (num_cells > (sizeof(stack_tiles) / sizeof(stack_tiles[0]))) {
        if (num_cells > SIZE_MAX / sizeof(int32_t)) {
            return -1;
        }
        tile_labels = (int32_t *)malloc(num_cells * sizeof(int32_t));
        if (!tile_labels) {
            return -1;
        }
    }

    size_t active_count = 0;
    if (threshold <= 0.0) {
        for (size_t idx = 0; idx < num_cells; ++idx) {
            const float *cell = subpixel_logits + idx * (size_t)rr;
            int hit = 0;
            for (int k = 0; k < rr; ++k) {
                if (!isnan(cell[k])) {
                    hit = 1;
                    break;
                }
            }
            tile_labels[idx] = hit ? -1 : 0;
            active_count += (size_t)hit;
        }
    } else if (threshold >= 1.0) {
        for (size_t idx = 0; idx < num_cells; ++idx) {
            const float *cell = subpixel_logits + idx * (size_t)rr;
            float m = cell_max_f32(cell, rr);
            int hit = (stable_sigmoid_f64((double)m) >= threshold) ? 1 : 0;
            tile_labels[idx] = hit ? -1 : 0;
            active_count += (size_t)hit;
        }
    } else {
        for (size_t idx = 0; idx < num_cells; ++idx) {
            const float *cell = subpixel_logits + idx * (size_t)rr;
            unsigned hit = 0;
            for (int k = 0; k < rr; ++k) {
                hit |= (unsigned)(cell[k] >= pass1_gate_f32);
            }
            tile_labels[idx] = hit ? -1 : 0;
            active_count += (size_t)hit;
        }
    }

    if (active_count == 0) {
        rc = 0;
        goto cleanup;
    }

    if (active_count <= (sizeof(stack_queue) / sizeof(stack_queue[0]))) {
        bfs_queue = stack_queue;
    } else {
        bfs_queue = (int32_t *)malloc(active_count * sizeof(int32_t));
        if (!bfs_queue) {
            rc = -1;
            goto cleanup;
        }
    }

    int64_t best_area = 0;
    int64_t second_area = 0;
    int64_t best_first_idx = -1;
    int64_t best_sum_x = 0;
    int64_t best_sum_y = 0;
    int32_t best_min_x = 0;
    int32_t best_min_y = 0;
    int32_t best_max_x = 0;
    int32_t best_max_y = 0;
    double best_prob_sum = 0.0;
    double best_peak_prob = 0.0;
    int32_t num_tile_comps = 0;

    for (int gy0 = 0; gy0 < h_grid; ++gy0) {
        for (int gx0 = 0; gx0 < w_grid; ++gx0) {
            size_t start_idx = (size_t)gy0 * (size_t)w_grid + (size_t)gx0;
            if (tile_labels[start_idx] != -1) {
                continue;
            }

            int32_t comp_id = ++num_tile_comps;
            tile_labels[start_idx] = comp_id;
            size_t q_head = 0;
            size_t q_tail = 0;
            bfs_queue[q_tail++] = (int32_t)start_idx;

            int y0 = gy0;
            int y1 = gy0 + 1;
            int x0 = gx0;
            int x1 = gx0 + 1;

            while (q_head < q_tail) {
                int32_t cur = bfs_queue[q_head++];
                int cy = cur / w_grid;
                int cx = cur % w_grid;
                if (cy < y0) y0 = cy;
                if (cy + 1 > y1) y1 = cy + 1;
                if (cx < x0) x0 = cx;
                if (cx + 1 > x1) x1 = cx + 1;

                if (cy > 0) {
                    int32_t nb = cur - w_grid;
                    if (tile_labels[nb] == -1) {
                        tile_labels[nb] = comp_id;
                        bfs_queue[q_tail++] = nb;
                    }
                }
                if (cy + 1 < h_grid) {
                    int32_t nb = cur + w_grid;
                    if (tile_labels[nb] == -1) {
                        tile_labels[nb] = comp_id;
                        bfs_queue[q_tail++] = nb;
                    }
                }
                if (cx > 0) {
                    int32_t nb = cur - 1;
                    if (tile_labels[nb] == -1) {
                        tile_labels[nb] = comp_id;
                        bfs_queue[q_tail++] = nb;
                    }
                }
                if (cx + 1 < w_grid) {
                    int32_t nb = cur + 1;
                    if (tile_labels[nb] == -1) {
                        tile_labels[nb] = comp_id;
                        bfs_queue[q_tail++] = nb;
                    }
                }
            }

            int ch = (y1 - y0) * r;
            int cw = (x1 - x0) * r;
            size_t npix = (size_t)ch * (size_t)cw;
            if (ensure_labels(&scratch, npix) != 0) {
                rc = -1;
                goto cleanup;
            }
            if (ensure_uf(&scratch, 1024u) != 0) {
                rc = -1;
                goto cleanup;
            }

            int32_t next_label = 1;
            int32_t *labels = scratch.labels;

            for (int gy = y0; gy < y1; ++gy) {
                for (int dy = 0; dy < r; ++dy) {
                    int py = (gy - y0) * r + dy;
                    int32_t *row_lbl = labels + (size_t)py * (size_t)cw;
                    const int32_t *up_row = (py > 0) ? (row_lbl - cw) : NULL;
                    int32_t left = 0;

                    for (int gx = x0; gx < x1; ++gx) {
                        int32_t *cell_lbl = row_lbl + (size_t)(gx - x0) * (size_t)r;
                        if (tile_labels[(size_t)gy * (size_t)w_grid + (size_t)gx] != comp_id) {
                            memset(cell_lbl, 0, (size_t)r * sizeof(int32_t));
                            left = 0;
                            continue;
                        }
                        const size_t tile_idx = (size_t)gy * (size_t)w_grid + (size_t)gx;
                        const float *row_logits =
                            subpixel_logits + tile_idx * (size_t)rr + (size_t)dy * (size_t)r;
                        const int32_t *up_cell = up_row ? (up_row + (size_t)(gx - x0) * (size_t)r) : NULL;

                        for (int dx = 0; dx < r; ++dx) {
                            if (!pixel_is_fg(row_logits[dx], threshold, logit_gate, use_logit_gate)) {
                                cell_lbl[dx] = 0;
                                left = 0;
                                continue;
                            }
                            int32_t up = up_cell ? up_cell[dx] : 0;
                            int32_t lbl;
                            if (up == 0 && left == 0) {
                                if ((size_t)next_label >= scratch.uf_cap) {
                                    if (ensure_uf(&scratch, (size_t)next_label + 1u) != 0) {
                                        rc = -1;
                                        goto cleanup;
                                    }
                                }
                                lbl = next_label++;
                                scratch.uf_parent[lbl] = lbl;
                                scratch.uf_aux[lbl] = 0;
                            } else if (up != 0 && left == 0) {
                                lbl = up;
                            } else if (up == 0) {
                                lbl = left;
                            } else if (up == left) {
                                lbl = up;
                            } else {
                                lbl = uf_union(scratch.uf_parent, scratch.uf_aux, up, left);
                            }
                            cell_lbl[dx] = lbl;
                            left = lbl;
                        }
                    }
                }
            }

            if (next_label <= 1) {
                continue;
            }

            int32_t n_final = 0;
            for (int32_t i = 1; i < next_label; ++i) {
                int32_t rt = i;
                while (scratch.uf_parent[rt] != rt) {
                    rt = scratch.uf_parent[rt];
                }
                scratch.uf_parent[i] = rt;
                if (rt == i) {
                    scratch.uf_aux[i] = ++n_final;
                }
            }
            for (int32_t i = 1; i < next_label; ++i) {
                scratch.uf_aux[i] = scratch.uf_aux[scratch.uf_parent[i]];
            }

            if (ensure_comps(&scratch, (size_t)n_final + 1u) != 0) {
                rc = -1;
                goto cleanup;
            }
            memset(scratch.area + 1, 0, (size_t)n_final * sizeof(int64_t));

            const int32_t *comp_map = scratch.uf_aux;
            for (int gy = y0; gy < y1; ++gy) {
                for (int dy = 0; dy < r; ++dy) {
                    int py = (gy - y0) * r + dy;
                    const int32_t *row_lbl = labels + (size_t)py * (size_t)cw;
                    const int64_t gy_pix = (int64_t)gy * (int64_t)r + (int64_t)dy;
                    const int64_t row_global_base = gy_pix * w_full;

                    for (int gx = x0; gx < x1; ++gx) {
                        const size_t tile_idx = (size_t)gy * (size_t)w_grid + (size_t)gx;
                        if (tile_labels[tile_idx] != comp_id) {
                            continue;
                        }
                        const int32_t *cell_lbl = row_lbl + (size_t)(gx - x0) * (size_t)r;
                        const float *row_logits =
                            subpixel_logits + tile_idx * (size_t)rr + (size_t)dy * (size_t)r;
                        const int64_t gx_base = (int64_t)gx * (int64_t)r;

                        for (int dx = 0; dx < r; ++dx) {
                            int32_t raw = cell_lbl[dx];
                            if (raw == 0) {
                                continue;
                            }
                            int32_t cid = comp_map[raw];
                            double prob = stable_sigmoid_f64((double)row_logits[dx]);
                            int64_t gx_pix = gx_base + (int64_t)dx;

                            if (scratch.area[cid] == 0) {
                                scratch.area[cid] = 1;
                                scratch.sum_x[cid] = gx_pix;
                                scratch.sum_y[cid] = gy_pix;
                                scratch.min_x[cid] = (int32_t)gx_pix;
                                scratch.min_y[cid] = (int32_t)gy_pix;
                                scratch.max_x[cid] = (int32_t)gx_pix;
                                scratch.max_y[cid] = (int32_t)gy_pix;
                                scratch.first_idx[cid] = row_global_base + gx_pix;
                                scratch.prob_sum[cid] = prob;
                                scratch.peak_prob[cid] = prob;
                            } else {
                                scratch.area[cid] += 1;
                                scratch.sum_x[cid] += gx_pix;
                                scratch.sum_y[cid] += gy_pix;
                                if ((int32_t)gx_pix < scratch.min_x[cid]) {
                                    scratch.min_x[cid] = (int32_t)gx_pix;
                                }
                                if ((int32_t)gx_pix > scratch.max_x[cid]) {
                                    scratch.max_x[cid] = (int32_t)gx_pix;
                                }
                                if ((int32_t)gy_pix > scratch.max_y[cid]) {
                                    scratch.max_y[cid] = (int32_t)gy_pix;
                                }
                                scratch.prob_sum[cid] += prob;
                                if (prob > scratch.peak_prob[cid]) {
                                    scratch.peak_prob[cid] = prob;
                                }
                            }
                        }
                    }
                }
            }

            for (int32_t cid = 1; cid <= n_final; ++cid) {
                int64_t a = scratch.area[cid];
                if (a <= 0) {
                    continue;
                }
                int64_t fidx = scratch.first_idx[cid];
                int is_new_best = 0;
                if (a > best_area) {
                    second_area = best_area;
                    best_area = a;
                    is_new_best = 1;
                } else if (a == best_area) {
                    second_area = best_area;
                    if (best_first_idx < 0 || fidx < best_first_idx) {
                        is_new_best = 1;
                    }
                } else if (a > second_area) {
                    second_area = a;
                }
                if (is_new_best) {
                    best_first_idx = fidx;
                    best_sum_x = scratch.sum_x[cid];
                    best_sum_y = scratch.sum_y[cid];
                    best_min_x = scratch.min_x[cid];
                    best_min_y = scratch.min_y[cid];
                    best_max_x = scratch.max_x[cid];
                    best_max_y = scratch.max_y[cid];
                    best_prob_sum = scratch.prob_sum[cid];
                    best_peak_prob = scratch.peak_prob[cid];
                }
            }
        }
    }

    if (best_area <= 0) {
        rc = 0;
        goto cleanup;
    }

    {
        double wf = (double)w_full;
        double hf = (double)h_full;
        double area_d = (double)best_area;
        out->x = ((double)best_sum_x / area_d + 0.5) / wf;
        out->y = ((double)best_sum_y / area_d + 0.5) / hf;
        out->confidence = best_prob_sum / area_d;
        out->peak_probability = best_peak_prob;
        out->bbox_xmin = (double)best_min_x / wf;
        out->bbox_ymin = (double)best_min_y / hf;
        out->bbox_xmax = ((double)best_max_x + 1.0) / wf;
        out->bbox_ymax = ((double)best_max_y + 1.0) / hf;
        out->area_ratio = area_d / (hf * wf);
        out->ambiguity = (double)second_area / area_d;
        out->best_area = (int32_t)best_area;
        out->second_area = (int32_t)second_area;
        rc = 1;
    }

cleanup:
    if (tile_labels != stack_tiles) {
        free(tile_labels);
    }
    if (bfs_queue && bfs_queue != stack_queue) {
        free(bfs_queue);
    }
    scratch_free(&scratch);
    return rc;
}
