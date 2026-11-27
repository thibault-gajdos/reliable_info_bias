
functions {
  vector clamp_vector(vector x, real lo, real hi) {
    vector[num_elements(x)] out;
    for (i in 1:num_elements(x))
      out[i] = fmin(fmax(x[i], lo), hi);
    return out;
  }

  real belief_V(real NB, real NR, int instr, real pw) {
    real a = 1 + NB;
    real b = 1 + NR;
    real m = a / (a + b);

    if (instr == 3 || instr == 4) return m;

    real rho = 0.90;

    real log_h_lo = pw * ((instr == 1) ? log1m(rho) : log1p(rho));
    real log_h_hi = pw * ((instr == 1) ? log1p(rho) : log1m(rho));

    real log_den = log_sum_exp(
      log_h_lo + beta_lcdf(0.5 | a, b),
      log_h_hi + beta_lccdf(0.5 | a, b)
    );

    real log_num = log_sum_exp(
      log_h_lo + beta_lcdf(0.5 | a + 1, b),
      log_h_hi + beta_lccdf(0.5 | a + 1, b)
    );

    return m * exp(log_num - log_den);
  }

  vector compute_evidence(int sample_size, array[] int color_data,
                          array[] real proba_data, real alpha, real beta,
                          real lambda, real V_b, real alpha0) {

    vector[2] evidence = rep_vector(0.0, 2);

    real V_b_clamped = fmin(fmax(V_b, 0.001), 0.999);

    evidence[1] += alpha0 * logit(V_b_clamped);

    for (s in 1:sample_size) {
      real log_odds = alpha * logit(proba_data[s]) + beta;

      evidence[color_data[s]] +=
        exp(lambda * (s - sample_size)) * log_odds;
    }

    return evidence;
  }

  vector subject_params(vector mu_pr, vector sigma_pr,
                        row_vector raw) {

    vector[6] p;

    // Alpha: reliability sensitivity
    p[1] = Phi_approx(mu_pr[1] + sigma_pr[1] * raw[1]) * 6;

    // Beta: reliability offset
    p[2] = mu_pr[2] + sigma_pr[2] * raw[2];

    // Lambda: sequential weighting
    p[3] = Phi_approx(mu_pr[3] + sigma_pr[3] * raw[3]);

    // Alpha0: prior weighting
    p[4] = Phi_approx(mu_pr[4] + sigma_pr[4] * raw[4]) * 6;

    // Delta: belief updating
    p[5] = Phi_approx(mu_pr[5] + sigma_pr[5] * raw[5]);

    // Rho: fixed instruction reliability
    p[6] = 0.90;

    return p;
  }

  real partial_sum(array[] int slice_indices, int start, int end,
                   vector mu_pr, vector sigma_pr, array[] int Tsubj,
                   array[,] int sample, array[,,] int color,
                   array[,,] real proba,
                   array[,] int choice, matrix param_raw,
                   array[,] int feedback, array[] int instr) {

    real lp = 0;

    for (i in 1:size(slice_indices)) {

      int n = slice_indices[i];

      vector[6] params =
        subject_params(mu_pr, sigma_pr, param_raw[n]);

      real NB = 0;
      real NR = 0;
      real pw = 1;

      for (t in 1:Tsubj[n]) {

        real V_b = belief_V(NB, NR, instr[n], pw);

        vector[2] evidence = compute_evidence(
          sample[n,t],
          color[n,t],
          proba[n,t],
          params[1],
          params[2],
          params[3],
          V_b,
          params[4]
        );

        int x = feedback[n,t];

        lp += categorical_lpmf(
          choice[n,t] |
          softmax(clamp_vector(evidence, -100, 100))
        );

        NB = params[5] * NB + x;
        NR = params[5] * NR + (1 - x);

        pw *= params[5];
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
  array[N] int<lower=1,upper=4> instr;

  int<lower=5> grainsize;
}

parameters {
  vector[5] mu_pr;
  vector<lower=0>[5] sigma_pr;
  matrix[N,5] param_raw;
}

model {
  array[N] int indices;

  mu_pr[1:3] ~ std_normal();
  mu_pr[4] ~ std_normal();
  mu_pr[5] ~ std_normal();

  sigma_pr ~ normal(0, 1);
  to_vector(param_raw) ~ std_normal();

  for (n in 1:N)
    indices[n] = n;

  target += reduce_sum(
    partial_sum, indices, grainsize,
    mu_pr, sigma_pr, Tsubj,
    sample, color, proba, choice,
    param_raw, feedback, instr
  );
}

generated quantities {

  // Population medians
  real mu_alpha = Phi_approx(mu_pr[1]) * 6;
  real mu_beta = mu_pr[2];
  real mu_lambda = Phi_approx(mu_pr[3]);
  real mu_alpha0 = Phi_approx(mu_pr[4]) * 6;
  real mu_delta = Phi_approx(mu_pr[5]);
  real mu_rho = 0.90;

  // Ratio of population medians
  real alpha0_alpha_ratio = mu_alpha0 / mu_alpha;

  // Individual parameters
  matrix[N,6] params;

  // Individual prior-to-evidence weighting ratios
  vector[N] individual_alpha0_alpha_ratio;

  array[N,T_max] real V_B =
    rep_array(-1.0, N, T_max);

  array[N,T_max] real y_pred =
    rep_array(-1.0, N, T_max);

  vector[sum(Tsubj)] log_lik;

  {
    int k = 0;

    for (n in 1:N) {

      real NB = 0;
      real NR = 0;
      real pw = 1;

      params[n] =
        subject_params(mu_pr, sigma_pr, param_raw[n])';

      individual_alpha0_alpha_ratio[n] =
        params[n,4] / params[n,1];

      for (t in 1:Tsubj[n]) {

        real V_b = belief_V(NB, NR, instr[n], pw);

        vector[2] evidence = compute_evidence(
          sample[n,t],
          color[n,t],
          proba[n,t],
          params[n,1],
          params[n,2],
          params[n,3],
          V_b,
          params[n,4]
        );

        vector[2] prob =
          softmax(clamp_vector(evidence, -100, 100));

        int x = feedback[n,t];

        k += 1;

        V_B[n,t] = V_b;

        log_lik[k] =
          categorical_lpmf(choice[n,t] | prob);

        y_pred[n,t] = categorical_rng(prob);

        NB = params[n,5] * NB + x;
        NR = params[n,5] * NR + (1 - x);

        pw *= params[n,5];
      }
    }
  }
}



