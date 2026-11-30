// Two-channel learning model with instruction-based prior.
//
// Belief V_B in conditions 1 (B) and 2 (R): Gauss-Legendre quadrature with
// K nodes on each half of (0,1). Conditions 3 (U) and 4 (N): closed form.
// Base-rate channel: P = alpha0 * logit(V_B) + beta0 * c, with c = +1 if
// instructed Blue, -1 if instructed Red, 0 in conditions U and N.
// rho (trust in the instruction) and delta_I (persistence of the instruction
// in the belief) are group-level parameters. The weight of the instruction in
// the belief at trial t is delta_I^(t-1); the feedback counts are discounted
// by the subject-level delta.


functions {
  vector clamp_vector(vector x, real lo, real hi) {
    vector[num_elements(x)] out;
    for (i in 1:num_elements(x)) {
      out[i] = fmin(fmax(x[i], lo), hi);
    }
    return out;
  }

  // Posterior mean of p under the belief
  //   f(p) proportional to h(p)^pw * p^NB * (1-p)^NR,
  // where h = 1-rho below 1/2 and 1+rho above 1/2 (instr = 1), or the
  // reverse (instr = 2). h is constant on each half, so each integral is
  // computed by Gauss-Legendre quadrature on (0, 1/2) and on (1/2, 1).
  // p_lo, p_hi: nodes on each half; lw: log weights (same on both halves).
  real belief_V(real NB, real NR, int instr, real pw, real rho,
                vector p_lo, vector p_hi, vector lw) {
    // No directional information: Beta(1+NB, 1+NR) mean.
    if (instr == 3 || instr == 4) return (1 + NB) / (2 + NB + NR);

    real log_h_lo = (instr == 1) ? pw * log1m(rho) : pw * log1p(rho);
    real log_h_hi = (instr == 1) ? pw * log1p(rho) : pw * log1m(rho);
    vector[2 * num_elements(lw)] lf = append_row(
      lw + NB * log(p_lo) + NR * log1m(p_lo) + log_h_lo,
      lw + NB * log(p_hi) + NR * log1m(p_hi) + log_h_hi);
    vector[2 * num_elements(lw)] lp = log(append_row(p_lo, p_hi));
    return exp(log_sum_exp(lf + lp) - log_sum_exp(lf));
  }

  vector compute_evidence(int sample_size, array[] int color_data,
                          array[] real proba_data,
                          real alpha, real beta, real lambda, real V_b,
                          real alpha0, real beta0, real c) {
    vector[2] evidence = rep_vector(0.0, 2);
    real V_b_clamped = fmin(fmax(V_b, 0.001), 0.999);
    real P = alpha0 * logit(V_b_clamped) + beta0 * c;
    evidence[1] += P;

    for (s in 1:sample_size) {
      real l = logit(proba_data[s]);
      int color_val = color_data[s];
      real log_odds = alpha * l + beta;
      evidence[color_val] += exp(lambda * (s - sample_size)) * log_odds;
    }
    return evidence;
  }

  // Six estimated subject parameters; position 7 holds the group-level rho.
  vector subject_params(vector mu_pr, vector sigma_pr, row_vector raw,
                        real rho) {
    vector[7] p;
    p[1] = Phi_approx(mu_pr[1] + sigma_pr[1] * raw[1]) * 6; // alpha
    p[2] = mu_pr[2] + sigma_pr[2] * raw[2];                 // beta
    p[3] = Phi_approx(mu_pr[3] + sigma_pr[3] * raw[3]);     // lambda
    p[4] = Phi_approx(mu_pr[4] + sigma_pr[4] * raw[4]) * 6; // alpha0
    p[5] = mu_pr[5] + sigma_pr[5] * raw[5];                 // beta0 (bias towards instructed colour)
    p[6] = Phi_approx(mu_pr[6] + sigma_pr[6] * raw[6]);     // delta (0,1)
    p[7] = rho;                                             // rho (group level)
    return p;
  }

  real partial_sum(array[] int slice_indices,
                   int start, int end,
                   vector mu_pr, vector sigma_pr,
                   array[] int Tsubj,
                   array[,] int sample,
                   array[,,] int color,
                   array[,,] real proba,
                   array[,] int choice,
                   matrix param_raw,
                   array[,] int feedback,
                   array[] int instr,
                   real rho, real delta_I,
                   vector p_lo, vector p_hi, vector lw) {
    real lp = 0;

    for (i in 1:size(slice_indices)) {
      int n = slice_indices[i];
      vector[7] params = subject_params(mu_pr, sigma_pr, param_raw[n], rho);
      real c = (instr[n] == 1) ? 1.0 : ((instr[n] == 2) ? -1.0 : 0.0);

      real NB = 0;
      real NR = 0;
      real pw = 1;  // delta_I^(t-1), weight of the instruction

      for (t in 1:Tsubj[n]) {
        real V_b = belief_V(NB, NR, instr[n], pw, rho, p_lo, p_hi, lw);
        vector[2] evidence = compute_evidence(sample[n, t], color[n, t],
                                              proba[n, t], params[1],
                                              params[2], params[3], V_b,
                                              params[4], params[5], c);
        lp += categorical_lpmf(choice[n, t] |
                               softmax(clamp_vector(evidence, -100, 100)));

        int x = feedback[n, t];
        NB = params[6] * NB + x;
        NR = params[6] * NR + (1 - x);
        pw *= delta_I;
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
  array[N, T_max, I_max] int color;
  array[N, T_max, I_max] real proba;
  array[N, T_max] int choice;
  array[N, T_max] int feedback;
  array[N] int<lower=1, upper=4> instr;  // 1=B, 2=R, 3=U, 4=N
  int<lower=5> grainsize;
}

transformed data {
  int K = 64;                 // Gauss-Legendre nodes per half of (0,1)
  vector[K] p_lo;
  vector[K] p_hi;
  vector[K] lw;
  {
    // Golub-Welsch: nodes and weights of K-point Gauss-Legendre on (-1,1).
    matrix[K, K] J = rep_matrix(0, K, K);
    for (k in 1:(K - 1)) {
      J[k, k + 1] = k / sqrt(4.0 * k * k - 1);
      J[k + 1, k] = J[k, k + 1];
    }
    vector[K] x = eigenvalues_sym(J);
    matrix[K, K] v = eigenvectors_sym(J);
    for (k in 1:K) {
      p_lo[k] = 0.25 + 0.25 * x[k];
      p_hi[k] = 0.75 + 0.25 * x[k];
      lw[k] = log(0.25 * 2 * square(v[1, k]));
    }
  }
}

parameters {
  vector[6] mu_pr;
  vector<lower=0>[6] sigma_pr;
  matrix[N, 6] param_raw;
  real<lower=0, upper=0.999> rho;  // trust in the instruction (group level)
  real<lower=0, upper=1> delta_I;  // persistence of the instruction (group level)
}

model {
  mu_pr[1:3] ~ std_normal();
  mu_pr[4] ~ std_normal();     // alpha0
  mu_pr[5] ~ normal(0, 0.5);   // beta0
  mu_pr[6] ~ std_normal();     // delta
  sigma_pr ~ normal(0, 1);
  to_vector(param_raw) ~ std_normal();
  rho ~ beta(1, 1);
  delta_I ~ beta(1, 1);

  array[N] int indices;
  for (n in 1:N) indices[n] = n;

  target += reduce_sum(partial_sum, indices, grainsize,
                       mu_pr, sigma_pr, Tsubj, sample, color,
                       proba, choice, param_raw, feedback, instr,
                       rho, delta_I, p_lo, p_hi, lw);
}

generated quantities {
  real mu_alpha  = Phi_approx(mu_pr[1]) * 6;
  real mu_beta   = mu_pr[2];
  real mu_lambda = Phi_approx(mu_pr[3]);
  real mu_alpha0 = Phi_approx(mu_pr[4]) * 6;
  real mu_beta0  = mu_pr[5];
  real mu_delta  = Phi_approx(mu_pr[6]);
  real mu_rho    = rho;
  real mu_delta_I = delta_I;

  matrix[N, 7] params;    // seventh column contains the group-level rho
  array[N, T_max] real V_B = rep_array(-1.0, N, T_max);
  array[N, T_max] real y_pred = rep_array(-1.0, N, T_max);
  vector[sum(Tsubj)] log_lik;

  {
    int k = 0;
    for (n in 1:N) {
      params[n] = subject_params(mu_pr, sigma_pr, param_raw[n], rho)';
      real c = (instr[n] == 1) ? 1.0 : ((instr[n] == 2) ? -1.0 : 0.0);

      real NB = 0;
      real NR = 0;
      real pw = 1;  // delta_I^(t-1), weight of the instruction

      for (t in 1:Tsubj[n]) {
        k += 1;
        real V_b = belief_V(NB, NR, instr[n], pw, rho, p_lo, p_hi, lw);
        V_B[n, t] = V_b;
        vector[2] evidence = compute_evidence(sample[n, t], color[n, t],
                                              proba[n, t], params[n, 1],
                                              params[n, 2], params[n, 3], V_b,
                                              params[n, 4], params[n, 5], c);
        vector[2] prob = softmax(clamp_vector(evidence, -100, 100));
        log_lik[k] = categorical_lpmf(choice[n, t] | prob);
        y_pred[n, t] = categorical_rng(prob);

        int x = feedback[n, t];
        NB = params[n, 6] * NB + x;
        NR = params[n, 6] * NR + (1 - x);
        pw *= delta_I;
      }
    }
  }
}

