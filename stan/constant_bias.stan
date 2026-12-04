// Choice model with a constant bias towards a reference colour.
//
// Evidence of the samples of trial t, for Blue:
//   L = sum_s sigma_s * exp(lambda * (s - n)) * (alpha * logit(pi_s) + beta),
// with sigma_s = +1 for a Blue sample and -1 for a Red sample, and n the
// number of samples of the trial.
// Choice: logit Pr(Blue) = L + o * K, with o = +1 if the subject's reference
// colour is Blue and -1 if it is Red. K is the subject's constant bias
// towards the reference colour, on the log-odds scale.
// The reference colour is the instructed colour in Experiment 13 and the
// majority colour of the feedback in Experiments 11 and 12.
// If bias_on = 0, K = 0 for all subjects (no bias).
//
// Subject parameters: alpha = exp(.), beta, lambda = Phi(.), K. Each is the
// transformation of mu + sigma * z, with z standard normal. K has one mean
// per group and a standard deviation common to the groups.

functions {
  real partial_sum(array[] int slice_indices, int start, int end,
                   vector mu_pr, vector sigma_pr, matrix raw,
                   vector K,
                   array[] int Tsubj, array[,] int sample,
                   array[,,] int color, array[,,] real proba,
                   array[,] int choice, array[] int ref) {
    real lp = 0;
    for (i in 1:size(slice_indices)) {
      int n = slice_indices[i];
      real alpha = exp(mu_pr[1] + sigma_pr[1] * raw[n, 1]);
      real beta = mu_pr[2] + sigma_pr[2] * raw[n, 2];
      real lambda = Phi_approx(mu_pr[3] + sigma_pr[3] * raw[n, 3]);
      real o = (ref[n] == 1) ? 1.0 : -1.0;
      for (t in 1:Tsubj[n]) {
        real L = 0;
        for (s in 1:sample[n, t]) {
          real sgn = (color[n, t, s] == 1) ? 1.0 : -1.0;
          L += sgn * exp(lambda * (s - sample[n, t]))
               * (alpha * logit(proba[n, t, s]) + beta);
        }
        lp += bernoulli_logit_lpmf(choice[n, t] == 1 | L + o * K[n]);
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
  array[N] int<lower=1, upper=2> ref;      // reference colour: 1 = Blue, 2 = Red
  int<lower=1> G;                          // number of groups
  array[N] int<lower=1, upper=G> grp;      // group of each subject
  int<lower=0, upper=1> bias_on;           // 0: K = 0 (no bias)
  int<lower=1> grainsize;
}

parameters {
  vector[3] mu_pr;                         // log alpha, beta, probit lambda
  vector<lower=0>[3] sigma_pr;
  matrix[N, 3] raw;
  vector[bias_on * G] mu_K;
  array[bias_on] real<lower=0> sigma_K;
  vector[bias_on * N] raw_K;
}

transformed parameters {
  vector[N] K = rep_vector(0, N);
  if (bias_on == 1) {
    for (n in 1:N) K[n] = mu_K[grp[n]] + sigma_K[1] * raw_K[n];
  }
}

model {
  mu_pr ~ std_normal();
  sigma_pr ~ normal(0, 1);
  to_vector(raw) ~ std_normal();
  mu_K ~ std_normal();
  sigma_K ~ normal(0, 1);
  raw_K ~ std_normal();

  array[N] int indices;
  for (n in 1:N) indices[n] = n;
  target += reduce_sum(partial_sum, indices, grainsize,
                       mu_pr, sigma_pr, raw, K, Tsubj, sample, color, proba,
                       choice, ref);
}

generated quantities {
  // Population medians
  real mu_alpha = exp(mu_pr[1]);
  real mu_beta = mu_pr[2];
  real mu_lambda = Phi_approx(mu_pr[3]);
  // Subject parameters: alpha, beta, lambda, K
  matrix[N, 4] params;
  // Mean of K over the subjects of each group
  vector[G] K_mean = rep_vector(0, G);
  vector[sum(Tsubj)] log_lik;
  array[N, T_max] int y_pred = rep_array(-1, N, T_max);

  {
    vector[G] n_grp = rep_vector(0, G);
    int k = 0;
    for (n in 1:N) {
      real alpha = exp(mu_pr[1] + sigma_pr[1] * raw[n, 1]);
      real beta = mu_pr[2] + sigma_pr[2] * raw[n, 2];
      real lambda = Phi_approx(mu_pr[3] + sigma_pr[3] * raw[n, 3]);
      real o = (ref[n] == 1) ? 1.0 : -1.0;
      params[n] = [alpha, beta, lambda, K[n]];
      K_mean[grp[n]] += K[n];
      n_grp[grp[n]] += 1;
      for (t in 1:Tsubj[n]) {
        real L = 0;
        k += 1;
        for (s in 1:sample[n, t]) {
          real sgn = (color[n, t, s] == 1) ? 1.0 : -1.0;
          L += sgn * exp(lambda * (s - sample[n, t]))
               * (alpha * logit(proba[n, t, s]) + beta);
        }
        log_lik[k] = bernoulli_logit_lpmf(choice[n, t] == 1 | L + o * K[n]);
        y_pred[n, t] = bernoulli_logit_rng(L + o * K[n]) == 1 ? 1 : 2;
      }
    }
    K_mean = K_mean ./ n_grp;
  }
}
