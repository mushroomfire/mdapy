// Copyright (c) 2022-2026, Yongchao Wu
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can
// obtain one at https://mozilla.org/MPL/2.0/.
//
// Anderson's mixing of the potentials of a response, on the host.
#pragma once

#include <cmath>
#include <cstddef>
#include <utility>
#include <vector>

namespace mdapy::dft {

// Anderson's mixing of a vector x with its image F(x): the next input from
// the residuals f = F(x) - x of the last steps, x + beta f less the
// combination of the differences of x + beta f that best cancels f.
class Anderson {
public:
    Anderson(double beta, int history) : beta_(beta), history_(history) {}
    std::vector<double> next(const std::vector<double>& x, const std::vector<double>& fx) {
        const std::size_t n = x.size();
        std::vector<double> f(n);
        for (std::size_t i = 0; i < n; ++i) f[i] = fx[i] - x[i];
        if (!last_x_.empty()) {
            std::vector<double> dx(n), df(n);
            for (std::size_t i = 0; i < n; ++i) {
                dx[i] = x[i] - last_x_[i];
                df[i] = f[i] - last_f_[i];
            }
            dxs_.push_back(std::move(dx));
            dfs_.push_back(std::move(df));
            if (static_cast<int>(dxs_.size()) > history_) {
                dxs_.erase(dxs_.begin());
                dfs_.erase(dfs_.begin());
                products_.erase(products_.begin());
                for (auto& row : products_) row.erase(row.begin());
            }
            // the products of the new difference with those kept
            std::vector<double> row(dfs_.size());
            for (std::size_t j = 0; j < dfs_.size(); ++j) {
                double s = 0.0;
                for (std::size_t k = 0; k < n; ++k) s += dfs_.back()[k] * dfs_[j][k];
                row[j] = s;
            }
            products_.push_back(std::move(row));
        }
        last_x_ = x;
        last_f_ = f;
        const std::size_t m = dxs_.size();
        std::vector<double> gamma(m, 0.0);
        if (m > 0) {  // (df^T df) gamma = df^T f, by elimination with pivots
            std::vector<double> a(m * m), b(m);
            for (std::size_t i = 0; i < m; ++i) {
                for (std::size_t j = 0; j <= i; ++j) a[i * m + j] = a[j * m + i] = products_[i][j];
                double s = 0.0;
                for (std::size_t k = 0; k < n; ++k) s += dfs_[i][k] * f[k];
                b[i] = s;
            }
            for (std::size_t i = 0; i < m; ++i) a[i * m + i] *= 1.0 + 1e-12;
            gamma = solve(a, b, m);
        }
        std::vector<double> out(n);
        for (std::size_t k = 0; k < n; ++k) {
            double v = x[k] + beta_ * f[k];
            for (std::size_t i = 0; i < m; ++i) v -= gamma[i] * (dxs_[i][k] + beta_ * dfs_[i][k]);
            out[k] = v;
        }
        return out;
    }

private:
    static std::vector<double> solve(std::vector<double> a, std::vector<double> b, std::size_t m) {
        for (std::size_t c = 0; c < m; ++c) {
            std::size_t p = c;
            for (std::size_t r = c + 1; r < m; ++r)
                if (std::fabs(a[r * m + c]) > std::fabs(a[p * m + c])) p = r;
            if (std::fabs(a[p * m + c]) < 1e-300) return std::vector<double>(m, 0.0);
            if (p != c) {
                for (std::size_t j = 0; j < m; ++j) std::swap(a[c * m + j], a[p * m + j]);
                std::swap(b[c], b[p]);
            }
            for (std::size_t r = c + 1; r < m; ++r) {
                const double q = a[r * m + c] / a[c * m + c];
                for (std::size_t j = c; j < m; ++j) a[r * m + j] -= q * a[c * m + j];
                b[r] -= q * b[c];
            }
        }
        std::vector<double> x(m);
        for (std::size_t c = m; c-- > 0;) {
            double s = b[c];
            for (std::size_t j = c + 1; j < m; ++j) s -= a[c * m + j] * x[j];
            x[c] = s / a[c * m + c];
        }
        return x;
    }
    double beta_;
    int history_;
    std::vector<double> last_x_, last_f_;
    std::vector<std::vector<double>> dxs_, dfs_;
    std::vector<std::vector<double>> products_;  // of df_i with df_j, j <= i
};

}  // namespace mdapy::dft
