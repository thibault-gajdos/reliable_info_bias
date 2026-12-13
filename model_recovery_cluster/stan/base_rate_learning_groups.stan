// Choice model with a base rate learned from the feedback: version of
// base_rate_learning.stan with two additions, for checks.
// 1. The feedback is real: a subject's feedback can be replaced by the frequency
//    of Blue feedback over the session (models *_smooth in R/fit_model.R). The
//    belief then depends on the trial number only, not on the sequence of
//    feedback. With 0/1 feedback, the model is that of base_rate_learning.stan.
// 2. lab_alpha, lab_alpha0, lab_beta0, lab_kappa = 1 give the parameter one
//    population mean per label (Exp 11: Unaware, Aware; Exp 13: True,
//    Deceptive): the mean of label l > 1 is the mean of label 1 plus d_*[l - 1].
//    With all four flags at 0, the model is that of base_rate_learning.stan.
//
//
// Belief: updated after each feedback F (1 if Blue was correct) by
//   f_{t+1}(p) proportional to Pr(F | p)^kappa * f_t(p)^delta,
// from f_1 = Beta(2 * V0_B, 2 * (1 - V0_B)), a prior of strength 2 with mean
// V0_B. Then f_t = Beta(1 + eB, 1 + eR), with
//   eB <- delta * eB + kappa * F, eR <- delta * eR + kappa * (1 - F),
// from eB = 2 * V0_B - 1 and eR = 1 - 2 * V0_B, and V_B is its mean.
// kappa < 1 is conservatism: each feedback counts less than in Bayes' rule.
// V0_B = 1/2 (uniform f_1) unless v0_on = 1. With v0_on = 1, V0 is the prior
// mean of the instructed colour: V0_B = V0 if Blue is instructed, 1 - V0 if Red
// is instructed, 1/2 without instruction.
// Evidence of the samples of trial t, for Blue:
//   L = sum_s sigma_s * exp(lambda * (s - n)) * (alpha * logit(pi_s) + beta),
// with sigma_s = +1 for a Blue sample and -1 for a Red sample.
// Choice: logit Pr(Blue) = L + alpha0 * logit(V_B) + beta0 * c, with c = +1
// if the instructed colour is Blue, -1 if it is Red, 0 without instruction.
//
// Flags: alpha0_fixed = 1 sets alpha0 = 1; delta_fixed = 1 sets delta = 1
// (no forgetting); beta0_on = 0 sets beta0 = 0; kappa_on = 0 sets kappa = 1
// (Bayes' rule for the feedback); v0_on = 0 sets V0 = 1/2 (uniform f_1).
// Subject parameters: alpha = exp(.), beta, lambda = Phi(.), alpha0 = exp(.),
// beta0, delta = inv_logit(.), kappa = exp(.), V0 = inv_logit(.). Each is the transformation of mu + sigma * z,
// with z standard normal. All parameters are common to the groups, except
// those with one mean per label (lab_* = 1).
// Prior of delta: mu ~ N(3, 2) on the logit scale. The memory horizon 1 / (1 - delta) then has a prior median
// of about 21 trials and a 95% prior interval of about 1.4 to 1000 trials.

functions {
  // Subject parameters: alpha, beta, lambda, alpha0, beta0, delta, kappa, V0
  vector subject_params(int n, row_vector off, vector mu_pr, vector sigma_pr, matrix raw,
                        vector mu_a0, array[] real sigma_a0, vector raw_a0,
                        vector mu_b0, array[] real sigma_b0, vector raw_b0,
                        vector mu_d, array[] real sigma_d, vector raw_d,
                        vector mu_k, array[] real sigma_k, vector raw_k,
                        vector mu_v, array[] real sigma_v, vector raw_v) {
    vector[8] p;
    p[1] = exp(mu_pr[1] + off[1] + sigma_pr[1] * raw[n, 1]);
    p[2] = mu_pr[2] + sigma_pr[2] * raw[n, 2];
    p[3] = Phi_approx(mu_pr[3] + sigma_pr[3] * raw[n, 3]);
    p[4] = (num_elements(mu_a0) == 0) ? 1.0 : exp(mu_a0[1] + off[2] + sigma_a0[1] * raw_a0[n]);
    p[5] = (num_elements(mu_b0) == 0) ? 0.0 : mu_b0[1] + off[3] + sigma_b0[1] * raw_b0[n];
    p[6] = (num_elements(mu_d) == 0) ? 1.0 : inv_logit(mu_d[1] + sigma_d[1] * raw_d[n]);
    p[7] = (num_elements(mu_k) == 0) ? 1.0 : exp(mu_k[1] + off[4] + sigma_k[1] * raw_k[n]);
    p[8] = (num_elements(mu_v) == 0) ? 0.5 : inv_logit(mu_v[1] + sigma_v[1] * raw_v[n]);
    return p;
  }

  // Prior mean of Blue, V0_B, from V0 (prior mean of the instructed colour)
  real prior_blue(vector p, real c) {
    return (c > 0) ? p[8] : ((c < 0) ? 1 - p[8] : 0.5);
  }

  // Log-odds of Blue on trial t, given the belief V_B
  real trial_logit(int n, int t, vector p, real V_b, real c,
                   array[,] int sample, array[,,] int color,
                   array[,,] real proba) {
    real L = 0;
    for (s in 1:sample[n, t]) {
      real sgn = (color[n, t, s] == 1) ? 1.0 : -1.0;
      L += sgn * exp(p[3] * (s - sample[n, t])) * (p[1] * logit(proba[n, t, s]) + p[2]);
    }
    return L + p[4] * logit(fmin(fmax(V_b, 0.001), 0.999)) + p[5] * c;
  }

  real partial_sum(array[] int slice_indices, int start, int end,
                   matrix off, vector mu_pr, vector sigma_pr, matrix raw,
                   vector mu_a0, array[] real sigma_a0, vector raw_a0,
                   vector mu_b0, array[] real sigma_b0, vector raw_b0,
                   vector mu_d, array[] real sigma_d, vector raw_d,
                   vector mu_k, array[] real sigma_k, vector raw_k,
                   vector mu_v, array[] real sigma_v, vector raw_v,
                   array[] int Tsubj, array[,] int sample,
                   array[,,] int color, array[,,] real proba,
                   array[,] int choice, array[,] real feedback,
                   array[] int instr_c) {
    real lp = 0;
    for (i in 1:size(slice_indices)) {
      int n = slice_indices[i];
      vector[8] p = subject_params(n, off[n], mu_pr, sigma_pr, raw, mu_a0, sigma_a0, raw_a0,
                                   mu_b0, sigma_b0, raw_b0, mu_d, sigma_d, raw_d,
                                   mu_k, sigma_k, raw_k, mu_v, sigma_v, raw_v);
      real eB = 2 * prior_blue(p, instr_c[n]) - 1;
      real eR = -eB;
      for (t in 1:Tsubj[n]) {
        real V_b = (1 + eB) / (2 + eB + eR);
        lp += bernoulli_logit_lpmf(choice[n, t] == 1 |
                                   trial_logit(n, t, p, V_b, instr_c[n], sample, color, proba));
        eB = p[6] * eB + p[7] * feedback[n, t];
        eR = p[6] * eR + p[7] * (1 - feedback[n, t]);
      }
    }
    return lp;
  }
}

data {
  int<lower=1> N;
  int<lower=1> T_max;
  int<lower=1> I_max;
  array[N] int<lower=1> Tsubj;
  array[N, T_max] int sample;
  array[N, T_max, I_max] int color;        // 1 = Blue, 2 = Red
  array[N, T_max, I_max] real proba;       // stated reliability, in (0, 1)
  array[N, T_max] int choice;              // 1 = Blue, 2 = Red
  array[N, T_max] real feedback;           // 1 = Blue correct, 0 = Red correct (or a frequency)
  array[N] int<lower=-1, upper=1> instr_c; // +1 instructed Blue, -1 instructed Red, 0 no instruction
  array[N] int<lower=1, upper=2> ref;      // reference colour: 1 = Blue, 2 = Red
  int<lower=1> G;                          // number of groups
  array[N] int<lower=1, upper=G> grp;      // group of each subject
  int<lower=0, upper=1> alpha0_fixed;      // 1: alpha0 = 1
  int<lower=0, upper=1> delta_fixed;       // 1: delta = 1
  int<lower=0, upper=1> beta0_on;          // 0: beta0 = 0
  int<lower=0, upper=1> kappa_on;          // 0: kappa = 1
  int<lower=0, upper=1> v0_on;             // 0: V0 = 1/2 (uniform f_1)
  int<lower=1> L;                          // number of labels
  array[N] int<lower=1, upper=L> lab;      // label of each subject
  int<lower=0, upper=1> lab_alpha;         // 1: one population mean of log alpha per label
  int<lower=0, upper=1> lab_alpha0;        // same for log alpha0
  int<lower=0, upper=1> lab_beta0;         // same for beta0
  int<lower=0, upper=1> lab_kappa;         // same for log kappa
  int<lower=1> grainsize;
}

transformed data {
  int A0 = 1 - alpha0_fixed;
  int DL = 1 - delta_fixed;
  int B0 = beta0_on;
  int KP = kappa_on;
  int V0 = v0_on;
  int LA = lab_alpha * (L - 1);
  int LA0 = lab_alpha0 * A0 * (L - 1);
  int LB0 = lab_beta0 * B0 * (L - 1);
  int LK = lab_kappa * KP * (L - 1);
}

parameters {
  vector[3] mu_pr;                         // log alpha, beta, probit lambda
  vector<lower=0>[3] sigma_pr;
  matrix[N, 3] raw;
  vector[A0] mu_a0;                        // log alpha0
  array[A0] real<lower=0> sigma_a0;
  vector[A0 * N] raw_a0;
  vector[B0] mu_b0;                        // beta0
  array[B0] real<lower=0> sigma_b0;
  vector[B0 * N] raw_b0;
  vector[DL] mu_d;                         // logit delta
  array[DL] real<lower=0> sigma_d;
  vector[DL * N] raw_d;
  vector[KP] mu_k;                         // log kappa
  array[KP] real<lower=0> sigma_k;
  vector[KP * N] raw_k;
  vector[V0] mu_v;                         // logit V0
  array[V0] real<lower=0> sigma_v;
  vector[V0 * N] raw_v;
  vector[LA] d_a;                          // label differences, log alpha
  vector[LA0] d_a0;                        // log alpha0
  vector[LB0] d_b0;                        // beta0
  vector[LK] d_k;                          // log kappa
}

transformed parameters {
  // Offset of each subject's population mean (columns: log alpha, log alpha0,
  // beta0, log kappa): 0 for label 1, d_*[lab - 1] otherwise
  matrix[N, 4] off = rep_matrix(0, N, 4);
  for (n in 1:N) {
    if (lab[n] > 1) {
      if (LA > 0) off[n, 1] = d_a[lab[n] - 1];
      if (LA0 > 0) off[n, 2] = d_a0[lab[n] - 1];
      if (LB0 > 0) off[n, 3] = d_b0[lab[n] - 1];
      if (LK > 0) off[n, 4] = d_k[lab[n] - 1];
    }
  }
}

model {
  mu_pr ~ std_normal();
  sigma_pr ~ normal(0, 1);
  to_vector(raw) ~ std_normal();
  mu_a0 ~ std_normal();
  sigma_a0 ~ normal(0, 1);
  raw_a0 ~ std_normal();
  mu_b0 ~ std_normal();
  sigma_b0 ~ normal(0, 1);
  raw_b0 ~ std_normal();
  mu_d ~ normal(3, 2);
  sigma_d ~ normal(0, 1);
  raw_d ~ std_normal();
  mu_k ~ normal(0, 2);
  sigma_k ~ normal(0, 1);
  raw_k ~ std_normal();
  mu_v ~ std_normal();
  sigma_v ~ normal(0, 1);
  raw_v ~ std_normal();
  d_a ~ std_normal();
  d_a0 ~ std_normal();
  d_b0 ~ std_normal();
  d_k ~ std_normal();

  array[N] int indices;
  for (n in 1:N) indices[n] = n;
  target += reduce_sum(partial_sum, indices, grainsize,
                       off, mu_pr, sigma_pr, raw, mu_a0, sigma_a0, raw_a0,
                       mu_b0, sigma_b0, raw_b0, mu_d, sigma_d, raw_d,
                       mu_k, sigma_k, raw_k, mu_v, sigma_v, raw_v,
                       Tsubj, sample, color, proba, choice, feedback, instr_c);
}

generated quantities {
  // Population medians (fixed values when the parameter is fixed)
  real mu_alpha = exp(mu_pr[1]);
  real mu_beta = mu_pr[2];
  real mu_lambda = Phi_approx(mu_pr[3]);
  real mu_alpha0 = (A0 == 1) ? exp(mu_a0[1]) : 1.0;
  real mu_beta0 = (B0 == 1) ? mu_b0[1] : 0.0;
  real mu_delta = (DL == 1) ? inv_logit(mu_d[1]) : 1.0;
  real mu_kappa = (KP == 1) ? exp(mu_k[1]) : 1.0;
  real mu_V0 = (V0 == 1) ? inv_logit(mu_v[1]) : 0.5;
  // Ratio of the population medians of label l + 1 to label 1 (alpha, alpha0,
  // kappa), and difference of the means (beta0)
  vector[LA] ratio_alpha = exp(d_a);
  vector[LA0] ratio_alpha0 = exp(d_a0);
  vector[LK] ratio_kappa = exp(d_k);
  vector[LB0] diff_beta0 = d_b0;
  // Subject parameters: alpha, beta, lambda, alpha0, beta0, delta, kappa, V0
  matrix[N, 8] params;
  // Constant bias towards the reference colour, on the log-odds scale:
  // K = o * (alpha0 * mean_t logit(V_B) + beta0 * c), o = +1 if the
  // reference colour is Blue, -1 if it is Red
  vector[N] K;
  // Mean of K over the subjects of each group
  vector[G] K_mean = rep_vector(0, G);
  vector[sum(Tsubj)] log_lik;
  array[N, T_max] int y_pred = rep_array(-1, N, T_max);

  {
    vector[G] n_grp = rep_vector(0, G);
    int k = 0;
    for (n in 1:N) {
      vector[8] p = subject_params(n, off[n], mu_pr, sigma_pr, raw, mu_a0, sigma_a0, raw_a0,
                                   mu_b0, sigma_b0, raw_b0, mu_d, sigma_d, raw_d,
                                   mu_k, sigma_k, raw_k, mu_v, sigma_v, raw_v);
      real o = (ref[n] == 1) ? 1.0 : -1.0;
      real eB = 2 * prior_blue(p, instr_c[n]) - 1;
      real eR = -eB;
      real sum_l = 0;
      params[n] = p';
      for (t in 1:Tsubj[n]) {
        real V_b = (1 + eB) / (2 + eB + eR);
        real eta = trial_logit(n, t, p, V_b, instr_c[n], sample, color, proba);
        k += 1;
        sum_l += logit(fmin(fmax(V_b, 0.001), 0.999));
        log_lik[k] = bernoulli_logit_lpmf(choice[n, t] == 1 | eta);
        y_pred[n, t] = bernoulli_logit_rng(eta) == 1 ? 1 : 2;
        eB = p[6] * eB + p[7] * feedback[n, t];
        eR = p[6] * eR + p[7] * (1 - feedback[n, t]);
      }
      K[n] = o * (p[4] * sum_l / Tsubj[n] + p[5] * instr_c[n]);
      K_mean[grp[n]] += K[n];
      n_grp[grp[n]] += 1;
    }
    K_mean = K_mean ./ n_grp;
  }
}
