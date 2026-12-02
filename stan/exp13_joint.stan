// Joint model of Experiment 13 (Explicit True and Explicit Deceptive).
//
// Belief V_B: Beta(1 + NB, 1 + NR) mean, with feedback counts discounted by
// the subject-level delta. The instruction does not enter the belief.
// Base-rate channel: P = alpha0 * logit(V_B) + beta0 * c, with c = +1 if
// instructed Blue, -1 if instructed Red.
//
// Each subject parameter is theta_i = g(mu + gamma * D_i + sigma * z_i), with
// D_i = 1 in the Deceptive group and 0 in the True group. gamma is the
// difference between the groups on the unconstrained scale; it is used only
// for the parameters with offset_on = 1, and is 0 otherwise.
// g = exp for alpha and alpha0, identity for beta and beta0, Phi for lambda
// and delta. If alpha0_zero = 1, alpha0 is fixed at 0 (no learning).
// Parameter order: 1 alpha, 2 beta, 3 lambda, 4 alpha0, 5 beta0, 6 delta.


functions {
  vector clamp_vector(vector x, real lo, real hi) {
    vector[num_elements(x)] out;
    for (i in 1:num_elements(x)) {
      out[i] = fmin(fmax(x[i], lo), hi);
    }
    return out;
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

  // Six subject parameters; x = mu + gamma * D + sigma .* raw on the
  // unconstrained scale.
  vector subject_params(vector mu_pr, vector gamma_eff, vector sigma_pr,
                        row_vector raw, int D, int alpha0_zero) {
    vector[6] x = mu_pr + gamma_eff * D + sigma_pr .* raw';
    vector[6] p;
    p[1] = exp(x[1]);                            // alpha
    p[2] = x[2];                                 // beta
    p[3] = Phi_approx(x[3]);                     // lambda
    p[4] = (alpha0_zero == 1) ? 0 : exp(x[4]);   // alpha0
    p[5] = x[5];                                 // beta0 (bias towards instructed colour)
    p[6] = Phi_approx(x[6]);                     // delta
    return p;
  }

  real partial_sum(array[] int slice_indices,
                   int start, int end,
                   vector mu_pr, vector gamma_eff, vector sigma_pr,
                   array[] int Tsubj,
                   array[,] int sample,
                   array[,,] int color,
                   array[,,] real proba,
                   array[,] int choice,
                   matrix param_raw,
                   array[,] int feedback,
                   array[] int instr,
                   array[] int D,
                   int alpha0_zero) {
    real lp = 0;

    for (i in 1:size(slice_indices)) {
      int n = slice_indices[i];
      vector[6] params = subject_params(mu_pr, gamma_eff, sigma_pr,
                                        param_raw[n], D[n], alpha0_zero);
      real c = (instr[n] == 1) ? 1.0 : -1.0;

      real NB = 0;
      real NR = 0;

      for (t in 1:Tsubj[n]) {
        real V_b = (1 + NB) / (2 + NB + NR);
        vector[2] evidence = compute_evidence(sample[n, t], color[n, t],
                                              proba[n, t], params[1],
                                              params[2], params[3], V_b,
                                              params[4], params[5], c);
        lp += categorical_lpmf(choice[n, t] |
                               softmax(clamp_vector(evidence, -100, 100)));

        int x = feedback[n, t];
        NB = params[6] * NB + x;
        NR = params[6] * NR + (1 - x);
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
  array[N] int<lower=1, upper=2> instr;      // 1 = instructed Blue, 2 = instructed Red
  array[N] int<lower=0, upper=1> D;          // 1 = Deceptive, 0 = True
  array[6] int<lower=0, upper=1> offset_on;  // group difference estimated for this parameter
  int<lower=0, upper=1> alpha0_zero;         // 1: alpha0 fixed at 0
  int<lower=5> grainsize;
}

transformed data {
  vector[6] on = to_vector(offset_on);
}

parameters {
  vector[6] mu_pr;
  vector[6] gamma;
  vector<lower=0>[6] sigma_pr;
  matrix[N, 6] param_raw;
}

transformed parameters {
  vector[6] gamma_eff = gamma .* on;
}

model {
  mu_pr[1] ~ std_normal();     // log alpha
  mu_pr[2] ~ std_normal();     // beta
  mu_pr[3] ~ std_normal();     // lambda (probit scale)
  mu_pr[4] ~ std_normal();     // log alpha0
  mu_pr[5] ~ normal(0, 0.5);   // beta0
  mu_pr[6] ~ std_normal();     // delta (probit scale)
  gamma ~ normal(0, 0.5);      // gamma with offset_on = 0 is not used: its posterior is its prior
  sigma_pr ~ normal(0, 1);
  to_vector(param_raw) ~ std_normal();

  array[N] int indices;
  for (n in 1:N) indices[n] = n;

  target += reduce_sum(partial_sum, indices, grainsize,
                       mu_pr, gamma_eff, sigma_pr, Tsubj, sample, color,
                       proba, choice, param_raw, feedback, instr, D,
                       alpha0_zero);
}

generated quantities {
  // Population medians in each group (True, Deceptive)
  real mu_T_alpha  = exp(mu_pr[1]);
  real mu_D_alpha  = exp(mu_pr[1] + gamma_eff[1]);
  real mu_T_beta   = mu_pr[2];
  real mu_D_beta   = mu_pr[2] + gamma_eff[2];
  real mu_T_lambda = Phi_approx(mu_pr[3]);
  real mu_D_lambda = Phi_approx(mu_pr[3] + gamma_eff[3]);
  real mu_T_alpha0 = (alpha0_zero == 1) ? 0 : exp(mu_pr[4]);
  real mu_D_alpha0 = (alpha0_zero == 1) ? 0 : exp(mu_pr[4] + gamma_eff[4]);
  real mu_T_beta0  = mu_pr[5];
  real mu_D_beta0  = mu_pr[5] + gamma_eff[5];
  real mu_T_delta  = Phi_approx(mu_pr[6]);
  real mu_D_delta  = Phi_approx(mu_pr[6] + gamma_eff[6]);

  matrix[N, 6] params;
  array[N, T_max] real V_B = rep_array(-1.0, N, T_max);
  array[N, T_max] real y_pred = rep_array(-1.0, N, T_max);
  vector[sum(Tsubj)] log_lik;
  // Total bias towards the instructed colour, on the log-odds scale:
  // c * alpha0 * mean_t logit(V_B) + beta0 (the base-rate channel P multiplied by c)
  vector[N] aligned_const;
  // The same, relative to alpha
  vector[N] aligned_bias;

  {
    int k = 0;
    for (n in 1:N) {
      params[n] = subject_params(mu_pr, gamma_eff, sigma_pr, param_raw[n],
                                 D[n], alpha0_zero)';
      real c = (instr[n] == 1) ? 1.0 : -1.0;

      real NB = 0;
      real NR = 0;
      real sum_l = 0;

      for (t in 1:Tsubj[n]) {
        k += 1;
        real V_b = (1 + NB) / (2 + NB + NR);
        V_B[n, t] = V_b;
        sum_l += logit(fmin(fmax(V_b, 0.001), 0.999));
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
      }
      aligned_const[n] = c * params[n, 4] * sum_l / Tsubj[n] + params[n, 5];
      aligned_bias[n] = aligned_const[n] / params[n, 1];
    }
  }
}
