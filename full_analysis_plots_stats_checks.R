# Complete five-model analysis; no model fitting is performed.
suppressPackageStartupMessages({library(cmdstanr); library(posterior); library(tidyverse); library(loo)})
# ==============================================================================
# 1. CONFIGURATION
# ==============================================================================

project_dir <- path.expand("~/Documents/GitHub/reliable_info_bias")
fits_dir <- file.path(
  project_dir,
  "stan/results/fits/exp11_unaware"
)
output_dir <- file.path(
  project_dir,
  "stan/results/five_model_analysis_complete_pairs"
)
ANALYSIS_MODEL <- "learning_2channel_instr"
USE_ET_PLACEHOLDER <- FALSE
RUN_LOO <- TRUE
# Parent of the exact saved-LOO folder stan/results/loo/exp11_unaware.
LOO_DIR <- file.path(project_dir, "stan/results/loo")
SHOW_PLOTS <- FALSE
# Optional exports; main figures and all statistical tables are always saved.
SAVE_STANDALONE <- FALSE
SAVE_EXTRA_DIAGNOSTIC_PLOTS <- FALSE
SAVE_MU_POSTERIORS <- FALSE
SAVE_SIGMA_POSTERIORS <- TRUE
SAVE_PARTICIPANT_PAIRS <- TRUE
PARTICIPANT_P_ADJUST <- "BH" # exploratory correlations across people, not MCMC draws
LOO_CORES <- 2L
SEED <- 4321L

figure_dir <- file.path(output_dir, "figures")
table_dir <- file.path(output_dir, "tables")
cache_dir <- file.path(project_dir, "stan/results/five_model_analysis/loo_cache")
for (folder in c(figure_dir, table_dir, cache_dir)) {
  dir.create(folder, recursive = TRUE, showWarnings = FALSE)
}
set.seed(SEED)
# ==============================================================================
# 3. GROUPS, MODELS AND PARAMETERS
# ==============================================================================

groups <- c(
  IU = "unaware_exp11",
  IA = "aware_exp11",
  EU = "aware_exp12",
  ET = "truthful_exp13",
  ED = "deceptive_exp13"
)
group_labels <- c(
  IU = "Implicit Unaware",
  IA = "Implicit Aware",
  EU = "Explicit Undirected",
  ET = "Explicit True",
  ED = "Explicit Deceptive"
)
group_cols <- c(
  IU = "#F4A3A3",
  IA = "#8FD694",
  EU = "#E69F00",
  ET = "#1B7837",
  ED = "#8B0000"
)
model_labels <- c(
  simple = "Basic",
  learning = "L",
  learning_2channels = "L & PW",
  learning_2channel_instr = "L & PW & PI",
  learning_2channels_instr_nobeta0 = "L & PW & PI (no beta0)"
)
new_model <- "learning_2channels_instr_nobeta0"
old_model <- "learning_2channel_instr"
model_parameters <- list(
  simple = c("mu_alpha", "mu_beta", "mu_lambda"),
  learning = c("mu_alpha", "mu_beta", "mu_lambda", "mu_delta"),
  learning_2channels = c("mu_alpha", "mu_beta", "mu_lambda", "mu_delta", "mu_alpha0", "mu_beta0"),
  learning_2channel_instr = c("mu_alpha", "mu_beta", "mu_lambda", "mu_delta", "mu_alpha0", "mu_beta0"),
  learning_2channels_instr_nobeta0 = c("mu_alpha", "mu_beta", "mu_lambda", "mu_delta", "mu_alpha0")
)
parameter_labels <- c(mu_alpha='alpha',mu_beta='beta',mu_lambda='lambda',mu_delta='delta',mu_alpha0='alpha[0]',mu_beta0='beta[0]',ratio='alpha[0]/alpha')
# alpha0 is reported, but not tested against 1 in isolation.
refs <- c(mu_alpha=1,mu_beta=0,mu_lambda=0,mu_delta=1,mu_beta0=0,ratio=1)
# Boundary reference values are visual guides, not tests of a point null.
issues <- list()
record_issue <- function(group,model,stage,message_text) {
  issues[[length(issues)+1L]] <<- tibble(group=group,model=model,stage=stage,message=message_text)
  message(group,' / ',model,' / ',stage,': ',message_text)
}
save_table <- function(x,name) {if(!ncol(x)) x <- tibble(message='No results available'); write.csv(x,file.path(table_dir,paste0(name,'.csv')),row.names=FALSE)}
save_fig <- function(p,name,w=11,h=7) {
  message('Saving figure: ',name)
  if (USE_ET_PLACEHOLDER && grepl(paste0('^',new_model),name) && !catalogue$exists[catalogue$group=='ET' & catalogue$model==new_model]) p <- p + labs(caption='ET missing: open/dashed marks, where present, use the WITH-beta0 fit for display only.')
  if(SHOW_PLOTS) print(p)
  ggsave(file.path(figure_dir,paste0(name,'.png')),p,width=w,height=h,dpi=300,bg='white')
}
safe <- function(expr,g,m,stage) tryCatch(expr,error=function(e) {record_issue(g,m,stage,conditionMessage(e)); NULL})
q <- function(x,p) unname(quantile(x,p))
sv <- function(x) tibble(median=median(x),lower=q(x,.025),upper=q(x,.975))
theme_paper <- theme_bw(base_size=14)+theme(panel.grid.minor=element_blank(),axis.title=element_text(size=16),axis.text=element_text(size=12),strip.text=element_text(size=14),legend.position='bottom',legend.title=element_blank())

load_bundle <- function(path) {
  env <- new.env(parent = globalenv())
  loaded <- load(path, envir = env)
  candidates <- loaded[vapply(
    loaded,
    function(nm) inherits(env[[nm]], "CmdStanMCMC"),
    logical(1)
  )]
  if (length(candidates) > 1L) stop(
    "Expected at most one CmdStanMCMC object in ", path,
    "; found ", length(candidates), "."
  )
  fit <- if (length(candidates) == 1L) env[[candidates]] else NULL
  # Files can contain a CmdStanMCMC, a precomputed loo object, or both.
  list(fit = fit, env = env, loaded_names = loaded)
  
}

# Build the actual observations from the data saved with the fit.
# Vector log_lik is assumed to follow the supplied Stan code: participant-major,
# then chronological trial order, omitting padded trials. Matrix output is indexed
# explicitly. The within-participant ordinal is used because original TrialNumber
# is not generally saved in data_list; stimuli and choices are checked as well.
observation_metadata <- function(env) {
  if (!exists("data_list", envir = env, inherits = FALSE) ||
      !exists("subjs", envir = env, inherits = FALSE)) return(NULL)
  dat <- env$data_list
  required <- c(
    "Tsubj",
    "sample",
    "choice",
    "color",
    "proba"
  )
  if (!all(required %in% names(dat))) return(NULL)
  ids <- as.character(env$subjs)
  if (length(ids) != length(dat$Tsubj) || anyNA(ids) || anyDuplicated(ids)) {
    stop("Participant IDs are missing, duplicated or inconsistent with Tsubj.")
  }
  rows <- vector("list", sum(dat$Tsubj))
  k <- 0L
  for (n in seq_along(ids)) {
    for (t in seq_len(dat$Tsubj[n])) {
      k <- k + 1L
      s <- dat$sample[n,t]
      if (!is.finite(s) || s < 1 || s != as.integer(s)) stop("Invalid sample count.")
      colour <- dat$color[n,t,seq_len(s)]
      probability <- dat$proba[n,t,seq_len(s)]
      choice <- dat$choice[n,t]
      if (!all(colour %in% 1:2) || !choice %in% 1:2 ||
          any(!is.finite(probability)) || any(probability <= 0 | probability >= 1)) {
        stop("Invalid observation data.")
      }
      feedback <- if ("feedback" %in% names(dat)) dat$feedback[n,t] else NA_real_
      evidence <- sum(ifelse(colour == 1, 1, -1) * qlogis(probability))
      rows[[k]] <- data.frame(
        subject = ids[n],
        n = n,
        trial = t,
        choice = choice,
        samples = s,
        colours = paste(colour, collapse = ","),
        reliabilities = paste(
          sprintf("%.12g", probability),
          collapse = ","
        ),
        feedback = feedback,
        net_evidence = evidence
      )
    }
  }
  bind_rows(rows)
}

# Return iterations x chains x valid observations, excluding padded cells.
extract_observation_draws <- function(fit, variable, meta) {
  a <- as.array(fit$draws(
    variables = variable,
    format = "draws_array"
  ))
  nm <- gsub(" ", "", dimnames(a)[[3]])
  vector_pattern <- paste0("^", variable, "\\[([0-9]+)\\]$")
  matrix_pattern <- paste0("^", variable, "\\[([0-9]+),([0-9]+)\\]$")
  if (all(grepl(vector_pattern, nm))) {
    index <- as.integer(sub(vector_pattern, "\\1", nm))
    if (!identical(sort(index), seq_along(index))) stop(
      "Nonconsecutive ",
      variable,
      " indices."
    )
    if (!is.null(meta) && length(index) != nrow(meta)) stop(
      variable,
      " length does not match valid trials."
    )
    return(a[,,order(index),drop = FALSE])
  }
  if (all(grepl(matrix_pattern, nm)) && !is.null(meta)) {
    wanted <- paste0(variable, "[", meta$n, ",", meta$trial, "]")
    index <- match(wanted, nm)
    if (anyNA(index)) stop(
      "Missing valid-trial cells in ",
      variable
    )
    return(a[,,index,drop = FALSE])
  }
  stop(
    "Unsupported ",
    variable,
    " layout or missing trial metadata."
  )
}
# The saved LOO files use their own exact names, shown in Finder.
# In particular: fitted model "learning_2channels_..." -> saved LOO "2channels_...".
loo_prefix <- c(
  simple = "simple",
  learning = "learning",
  learning_2channels = "2channels",
  learning_2channel_instr = "learning_2channel_instr",
  learning_2channels_instr_nobeta0 = "learning_2channels_instr_nobeta0"
)
loo_file_candidates <- function(row) {
  filename <- paste0(loo_prefix[[row$model]], "_",
                     groups[[row$group]], ".rdata")
  filenames <- unique(c(filename, row$filename))
  if (row$model == new_model) filenames <- unique(c(filename, row$filename,
                                                    paste0("learning_2channel_instr_nobeta0_", groups[[row$group]], ".rdata")))
  paths <- file.path(LOO_DIR, "exp11_unaware", filenames)
  hits <- paths[file.exists(paths)]
  if (length(hits)) return(hits)
  character(0) # Do not use archived LOO objects.
}

# LOO objects can have been saved directly as RDS, inside a named list,
# or as one of the objects in an RData file.
collect_loo_objects <- function(x, depth = 0L) {
  if (inherits(x, "loo")) return(list(x))
  if (depth >= 4L || !is.list(x)) return(list())
  out <- list()
  for (item in x) {
    out <- c(out, collect_loo_objects(item, depth + 1L))
    if (length(out) > 30L) break
  }
  out
}

read_saved_loo <- function(path) {
  if (grepl("\\.rds$", path, ignore.case = TRUE)) {
    container <- readRDS(path)
  } else {
    e <- new.env(parent = globalenv())
    loaded <- load(path, envir = e)
    container <- mget(loaded, envir = e, inherits = FALSE)
  }
  objs <- collect_loo_objects(container)
  if (length(objs) != 1L) stop("Expected exactly one loo object in ", path,
                               "; found ", length(objs), ".")
  obj <- objs[[1]]
  if (is.null(obj$pointwise) || !is.matrix(obj$pointwise) ||
      !all(c("elpd_loo", "p_loo") %in% rownames(obj$estimates))) {
    stop("Saved object lacks valid pointwise LOO or estimate components: ", path)
  }
  # Occasionally saved results contain their original observation metadata.
  metadata <- NULL
  if (is.list(container) && !inherits(container, "loo")) {
    if (is.data.frame(container$metadata)) metadata <- container$metadata
    if (is.null(metadata) && is.list(container$result) &&
        is.data.frame(container$result$metadata)) metadata <- container$result$metadata
  }
  list(loo = obj, metadata = metadata)
}

load_saved_loo_for_fit <- function(row) {
  candidates <- loo_file_candidates(row)
  if (!length(candidates)) return(NULL)
  if (length(candidates) > 1L) stop(
    "Ambiguous saved LOO objects for ", row$model, "/", row$group,
    ". Keep a single matching object or specify its path:\n",
    paste(candidates, collapse = "\n"))
  path <- candidates[[1]]
  loaded <- read_saved_loo(path)
  result <- list(
    loo = loaded$loo,
    metadata = loaded$metadata,
    draws = NA_integer_,
    source = path,
    # Only explicit saved metadata can establish association of LOO rows with
    # concrete trials. Metadata inferred later from the fit is NOT verification.
    order_verified = !is.null(loaded$metadata)
  )
  message("Using saved LOO for ", row$group, " / ", row$model,
          " from ", basename(path))
  result
}

compute_loo <- function(fit, meta, row) {
  cache_path <- file.path(cache_dir,
                          paste0(row$model, "_", row$group, ".rds"))
  signature <- list(version = 5L, md5 = row$md5,
                    loo_version = as.character(packageVersion("loo")))
  if (file.exists(cache_path)) {
    cached <- tryCatch(readRDS(cache_path), error = function(e) NULL)
    if (!is.null(cached) && identical(cached$signature, signature))
      return(cached$result)
  }
  if (is.null(fit)) stop("No CmdStanMCMC object and no saved LOO object.")
  a <- extract_observation_draws(fit, "log_lik", meta)
  if (any(!is.finite(a))) stop("Non-finite log_lik values.")
  if (!is.null(meta) && dim(a)[3] != nrow(meta))
    stop("log_lik/valid-trial count mismatch.")
  centered <- sweep(a, 3, apply(a, 3, max), "-")
  r_eff <- loo::relative_eff(exp(centered), cores = LOO_CORES)
  rm(centered)
  obj <- loo::loo(a, r_eff = r_eff, cores = LOO_CORES)
  result <- list(
    loo = obj,
    metadata = meta,
    draws = dim(a)[1] * dim(a)[2],
    source = "recomputed_from_fit_log_lik",
    # Only a generated vector with explicit saved observation ordering can
    # establish pointwise trial identity. See observation_metadata() notes.
    order_verified = !is.null(meta) && all(grepl("^log_lik\\[[0-9]+,[0-9]+\\]$",gsub(" ","",dimnames(a)[[3]])))
  )
  saveRDS(list(signature = signature, result = result), cache_path)
  result
}

# Search the *exact named .rdata fit file* for an embedded loo object.
# The filenames in Finder do not tell us whether those files actually contain LOO.
load_embedded_loo <- function(bundle, row, meta) {
  names_to_check <- setdiff(bundle$loaded_names,
                            bundle$loaded_names[vapply(bundle$loaded_names,
                                                       function(n) inherits(bundle$env[[n]], "CmdStanMCMC"),
                                                       logical(1))])
  found <- list()
  for (nm in names_to_check) {
    z <- collect_loo_objects(bundle$env[[nm]])
    if (length(z)) found <- c(found, z)
  }
  if (!length(found)) return(NULL)
  if (length(found) != 1L) stop("More than one embedded loo result in ",
                                row$filename, "; cannot select one safely.")
  obj <- found[[1L]]
  if (!is.matrix(obj$pointwise) ||
      !all(c("elpd_loo", "p_loo") %in% rownames(obj$estimates)))
    stop("Embedded LOO object has incomplete components in ", row$filename)
  if (!is.null(meta) && nrow(obj$pointwise) != nrow(meta))
    stop("Embedded LOO observations do not match saved data in ", row$filename)
  list(loo = obj, metadata = meta, draws = NA_integer_,
       source = paste0("embedded in ", row$filename),
       order_verified = FALSE)
}

# Load actual fits once; missing ET no-beta0 is handled only after extraction.
# Search the original folder first, then exact alternative filenames in all fit folders.
fit_root <- file.path(project_dir, "stan/results/fits")
resolve_fit_path <- function(model, group) {
  prefixes <- model
  if (model == new_model) prefixes <- c(model, "learning_2channel_instr_nobeta0")
  filenames <- paste0(prefixes, "_", groups[[group]], ".rdata")
  direct <- file.path(fits_dir, filenames)
  hits <- direct[file.exists(direct)]
  # Do not search archived fits in the old folder.
  if (length(hits) > 1L) stop("Ambiguous fit for ", group, " / ", model, ": ", paste(hits, collapse = "; "))
  if (length(hits)) return(hits[[1]])
  message("Missing fit; searched ", fit_root, " for ", paste(filenames, collapse = " or "))
  direct[[1]]
}
catalogue <- as_tibble(expand.grid(group=names(groups),model=names(model_labels),stringsAsFactors=FALSE)) %>%
  mutate(path=map2_chr(model,group,resolve_fit_path),filename=basename(path),exists=file.exists(path))
save_table(catalogue,'input_files')
cat("\n===== INPUT FILES: ALL MODELS AND GROUPS =====\n")
print(catalogue %>% select(group, model, filename, exists), n = Inf, width = Inf)
P <- list()
D <- A <- H <- diagnostics <- sampler_rows <- overview <- L <- list()
for(i in seq_len(nrow(catalogue))) {
  row <- catalogue[i,]; g <- row$group; m <- row$model; key <- paste(g,m,sep='/')
  if(!row$exists) {record_issue(g,m,'fit','Missing fit'); next}
  message('Reading ',row$filename)
  b <- safe(load_bundle(row$path),g,m,'load'); if(is.null(b)) next
  fit <- b$fit; if(is.null(fit)) {record_issue(g,m,'fit','No CmdStanMCMC');next}
  # Read only required parameter blocks, not predictions/log likelihood.
  safe({
    d <- as.data.frame(fit$draws(variables=model_parameters[[m]],format='draws_df'))
    stopifnot(all(model_parameters[[m]] %in% names(d)))
    if('mu_alpha0' %in% names(d)) d$ratio <- d$mu_alpha0/d$mu_alpha
    D[[key]] <- d %>% mutate(group=g,model=m,source_model=m,placeholder=FALSE)
  },g,m,'population draws')
  safe({
    a <- fit$draws(variables=c('mu_pr','sigma_pr','param_raw'),format='draws_array')
    ga <- fit$draws(variables=model_parameters[[m]],format='draws_array')
    s <- bind_rows(posterior::summarise_draws(a,'rhat','ess_bulk','ess_tail'),posterior::summarise_draws(ga,'rhat','ess_bulk','ess_tail')) %>% mutate(group=g,model=m,flag=!is.finite(rhat)|rhat>1.01|!is.finite(ess_bulk)|ess_bulk<400|!is.finite(ess_tail)|ess_tail<400)
    diagnostics[[key]] <- s
    h <- as.data.frame(posterior::as_draws_df(a)) %>% select(matches('^(mu_pr|sigma_pr)\\[')) %>% pivot_longer(everything(),names_to='parameter',values_to='value')
    if(nrow(h)) H[[key]] <- mutate(h, group=g, model=m)
    sm <- safe(as.data.frame(fit$diagnostic_summary()),g,m,'sampler')
    total <- function(n) if(!is.null(sm)&&n %in% names(sm)&&all(is.finite(sm[[n]]))) sum(sm[[n]]) else NA_real_
    div <- total('num_divergent'); td <- total('num_max_treedepth')
    eb <- if(!is.null(sm)&&'ebfmi' %in% names(sm)&&all(is.finite(sm$ebfmi))) min(sm$ebfmi) else NA_real_
    if(!is.null(sm)) sampler_rows[[key]] <- mutate(sm,group=g,model=m)
    overview[[key]] <- tibble(group=g,model=m,chains=dim(a)[2],max_rhat=if(all(is.finite(s$rhat))) max(s$rhat) else NA_real_,min_bulk_ess=if(all(is.finite(s$ess_bulk))) min(s$ess_bulk) else NA_real_,min_tail_ess=if(all(is.finite(s$ess_tail))) min(s$ess_tail) else NA_real_,flagged=sum(s$flag),divergences=div,treedepth_hits=td,min_ebfmi=eb,status=if(anyNA(c(div,td,eb))||any(!is.finite(s$rhat)|!is.finite(s$ess_bulk)|!is.finite(s$ess_tail))) 'Incomplete' else if(any(s$flag)||div>0||td>0||eb<.3||dim(a)[2]<2) 'Check' else 'Pass')
  },g,m,'convergence')
  safe({
    # Prefer saved transformed participant parameters; older models may
    # only save the non-centred hierarchical parameters.
    a <- tryCatch(fit$draws(variables='params',format='draws_matrix'),
                  error=function(e) NULL)
    nm <- if(is.null(a)) character() else grep('^params\\[[0-9]+,1\\]$',colnames(a),value=TRUE)
    if(length(nm)) {
      participant <- as.integer(sub('^params\\[([0-9]+),1\\]$','\\1',nm))
      alpha_draws <- as.matrix(a[,nm,drop=FALSE])
      alpha_source <- 'Saved transformed params'
    } else {
      # Assumes alpha is index 1 and raw parameters are N x K, as in
      # the supplied two-channel Stan model. Check old Stan code if different.
      a <- fit$draws(variables=c('mu_pr','sigma_pr','param_raw','mu_alpha'),format='draws_matrix')
      nm <- grep('^param_raw\\[[0-9]+,1\\]$',colnames(a),value=TRUE)
      if(!length(nm)) stop('No param_raw[n,1] found; inspect original Stan parameter layout')
      participant <- as.integer(sub('^param_raw\\[([0-9]+),1\\]$','\\1',nm))
      phi_approx <- function(x) plogis(0.07056*x^3+1.5976*x)
      mu <- a[,'mu_pr[1]']; sigma <- a[,'sigma_pr[1]']
      # Verify the population transformation against the saved draws.
      if(!isTRUE(all.equal(as.numeric(6*phi_approx(mu)),as.numeric(a[,'mu_alpha']),tolerance=1e-6)))
        stop('Saved mu_alpha does not match 6*Phi_approx(mu_pr[1]); check original Stan model')
      alpha_draws <- 6*phi_approx(sweep(sweep(as.matrix(a[,nm,drop=FALSE]),1,sigma,'*'),1,mu,'+'))
      alpha_source <- 'Reconstructed from non-centred draws (verify Stan layout)'
    }
    colnames(alpha_draws) <- paste0('alpha[',participant,']')
    A[[key]] <- posterior::summarise_draws(posterior::as_draws_matrix(alpha_draws),median=median,lower=function(x) q(x,.025),upper=function(x) q(x,.975)) %>% mutate(group=g,model=m,source_model=m,placeholder=FALSE,participant=as.integer(sub('^alpha\\[([0-9]+)\\]$','\\1',variable)),alpha_source=alpha_source)
  },g,m,'individual alpha')
  # Participant-level matrix: use saved transformed parameters only.
  # Order follows the current instructed-prior Stan layouts; other models
  # are deliberately not mapped without checking their Stan source.
  if(SAVE_PARTICIPANT_PAIRS && m %in% c(old_model,new_model)) safe({
    index_names <- if(m==old_model) c('mu_alpha','mu_beta','mu_lambda','mu_alpha0','mu_beta0','mu_delta') else c('mu_alpha','mu_beta','mu_lambda','mu_alpha0','mu_delta')
    ps <- as_tibble(fit$summary(variables='params'))
    ix <- stringr::str_match(ps$variable,'^params\\[([0-9]+),([0-9]+)\\]$')
    ps <- ps %>% mutate(participant=as.integer(ix[,2]), index=as.integer(ix[,3])) %>% filter(!is.na(index),!is.na(participant))
    stopifnot(nrow(ps)>0, setequal(ps$index,seq_along(index_names)), !anyDuplicated(ps$variable), all(is.finite(ps$mean)), nrow(ps)==n_distinct(ps$participant)*length(index_names))
    P[[key]] <- ps %>% transmute(participant,parameter=index_names[index],value=mean) %>% pivot_wider(names_from=parameter,values_from=value) %>% mutate(group=g,model=m)
  },g,m,'participant pairs (verify Stan index order)')
  if(RUN_LOO) {
    meta <- safe(observation_metadata(b$env),g,m,'trial metadata')
    z <- safe(load_embedded_loo(b,row,meta),g,m,'embedded LOO')
    if(is.null(z)) z <- safe(load_saved_loo_for_fit(row),g,m,'saved LOO')
    if(!is.null(z)&&!is.null(meta)&&nrow(z$loo$pointwise)!=nrow(meta)) z <- NULL
    if(!is.null(z)&&!is.null(meta)&&!is.null(z$metadata)&&!isTRUE(all.equal(z$metadata,meta,check.attributes=FALSE))) z <- NULL
    if(!is.null(z)&&is.null(z$metadata)) z$metadata <- meta
    if(is.null(z)) {row$md5 <- unname(tools::md5sum(row$path)); z <- safe(compute_loo(fit,meta,row),g,m,'compute LOO')}
    if(!is.null(z)) L[[key]] <- z
  }
  rm(b,fit); invisible(gc())
}
# Genuine fit tables only. A missing fit never becomes a passing diagnostic.
save_table(bind_rows(diagnostics),'convergence_parameters')
save_table(bind_rows(sampler_rows),'sampler_by_chain')
ov <- catalogue %>% select(group,model,exists) %>% left_join(if(length(overview)) bind_rows(overview) else tibble(group=character(),model=character(),status=character()),by=c('group','model')) %>% mutate(status=coalesce(status,if_else(exists,'Unavailable','Missing fit')))
save_table(ov,'convergence_summary')
if(!length(D)) stop('No population draws could be read; check filenames and saved fits.')
real <- bind_rows(D)
# Only use fallback if the requested file does not exist, never if a real fit fails.
if(USE_ET_PLACEHOLDER && !catalogue$exists[catalogue$group=='ET' & catalogue$model==new_model]) {
  oldkey <- paste('ET',old_model,sep='/'); newkey <- paste('ET',new_model,sep='/')
  if(!is.null(D[[oldkey]])) D[[newkey]] <- D[[oldkey]] %>% select(-mu_beta0) %>% mutate(model=new_model,placeholder=TRUE)
  if(!is.null(A[[oldkey]])) A[[newkey]] <- A[[oldkey]] %>% mutate(model=new_model,placeholder=TRUE)
}
plot_draws <- bind_rows(D)
long <- function(d) d %>% pivot_longer(any_of(names(parameter_labels)),names_to='parameter',values_to='value') %>% filter(is.finite(value)) %>% mutate(parameter=factor(parameter,levels=names(parameter_labels)),group=factor(group,levels=names(groups)))
real_long <- long(real); display_long <- long(plot_draws)
summary_fun <- function(d) d %>% group_by(model,group,parameter,source_model,placeholder) %>% summarise(median=median(value),lower=q(value,.025),upper=q(value,.975),.groups='drop')
S <- summary_fun(real_long); PS <- summary_fun(display_long)
S <- S %>% left_join(real_long %>% group_by(model,group,parameter) %>% summarise(mean=mean(value),sd=sd(value),.groups='drop'),by=c('model','group','parameter'))
save_table(S,'population_median_summaries');save_table(PS,'display_summaries_INCLUDES_MARKED_PLACEHOLDER')
reference_results <- real_long %>% mutate(reference=unname(refs[as.character(parameter)])) %>% filter(!is.na(reference), !parameter %in% c('mu_lambda','mu_delta')) %>% group_by(model,group,parameter,reference) %>% summarise(probability_above=mean(value>reference),probability_below=mean(value<reference),lower=q(value,.025),upper=q(value,.975),.groups='drop') %>% mutate(excludes_reference=lower>reference|upper<reference)
save_table(reference_results,'reference_probabilities')
# Differences between independently fitted groups (Monte Carlo pairing).
contrasts <- list()
for(m in names(model_labels)) for(p in names(parameter_labels)) {
  d <- filter(real_long,model==m,parameter==p); gs <- unique(as.character(d$group));if(length(gs)<2) next
  for(pair in combn(gs,2,simplify=FALSE)) {
    x <- d$value[d$group==pair[1]]; y <- d$value[d$group==pair[2]]; n <- min(length(x),length(y)); z <- sample(x,n)-sample(y,n)
    contrasts[[length(contrasts)+1L]] <- bind_cols(tibble(model=m,parameter=p,group1=pair[1],group2=pair[2]),sv(z),tibble(mean_difference=mean(z),probability_greater=mean(z>0),probability_lower=mean(z<0),CrI_excludes_zero=q(z,.025)>0|q(z,.975)<0))
  }
}
contrast_table <- bind_rows(contrasts)
save_table(contrast_table,'between_group_population_median_contrasts')
# Compare posterior summaries across models, not a joint posterior contrast.
compare <- S %>% filter(model %in% c(old_model,new_model),parameter %in% c('mu_alpha0','ratio')) %>% select(group,parameter,model,median,lower,upper) %>% pivot_wider(names_from=model,values_from=c(median,lower,upper))
save_table(compare,'alpha0_and_ratio_with_without_beta0')
# Publication plots, with ET placeholder visibly identified in every affected figure.
parameter_plot_labels <- c(
  mu_alpha = "Reliability~distortion~(alpha)",
  mu_beta = "Reliability~distortion~(beta)",
  mu_lambda = "Sequential~weighting~(lambda)",
  mu_delta = "Belief~updating~(delta)",
  mu_alpha0 = "Prior~weighting~(alpha[0])",
  mu_beta0 = "Constant~response~bias~(beta[0])",
  ratio = "alpha[0]/alpha"
)
lab <- labeller(parameter=as_labeller(parameter_plot_labels,label_parsed))
ref_df <- tibble(parameter=factor(names(refs),levels=names(parameter_labels)),reference=unname(refs))
col_scale <- scale_colour_manual(values=group_cols,labels=group_labels)
fill_scale <- scale_fill_manual(values=group_cols,labels=group_labels)
proxy_note <- function(d) if(any(d$placeholder)) 'PROVISIONAL: ET uses WITH-beta0 fit; beta0 hidden, not refitted.' else NULL
curve_results <- list()
for(m in names(model_labels)) {
  d <- filter(display_long,model==m); s <- filter(PS,model==m); if(!nrow(d)) next
  r <- filter(ref_df,parameter %in% unique(d$parameter)); note <- proxy_note(d)
  p <- ggplot(d,aes(value,colour=group,fill=group,linetype=placeholder))+geom_density(alpha=.12,linewidth=.9)+geom_vline(data=r,aes(xintercept=reference),inherit.aes=FALSE,linetype=3)+facet_wrap(~parameter,scales='free',ncol=3,labeller=lab)+col_scale+fill_scale+scale_linetype_manual(values=c('FALSE'='solid','TRUE'='dashed'),guide='none')+labs(title=model_labels[m],x='Population median',y='Posterior density')+theme_paper+guides(fill='none')
  save_fig(p,paste0(m,'_posterior_distributions'),13,8)
  p <- ggplot(s,aes(group,median,colour=group,shape=placeholder))+geom_hline(data=r,aes(yintercept=reference),inherit.aes=FALSE,linetype=3)+geom_linerange(aes(ymin=lower,ymax=upper,linetype=placeholder),linewidth=.9)+geom_point(size=3)+facet_wrap(~parameter,scales='free_y',ncol=3,labeller=lab)+col_scale+scale_shape_manual(values=c('FALSE'=16,'TRUE'=1),guide='none')+scale_linetype_manual(values=c('FALSE'='solid','TRUE'='dashed'),guide='none')+labs(title=model_labels[m],x='Group',y='Population median')+theme_paper+theme(legend.position='none')
  save_fig(p,paste0(m,'_population_medians_Figure6'),13,8)
  # Pair plots use paired draws from actual fits only.
  pairs <- list(alpha0_delta=c('mu_alpha0','mu_delta'),alpha0_beta0=c('mu_alpha0','mu_beta0'),alpha_beta=c('mu_alpha','mu_beta'),alpha_lambda=c('mu_alpha','mu_lambda'))
  for(n in names(pairs)) {
    pair <- pairs[[n]]; if(!all(pair %in% model_parameters[[m]])) next
    dd <- filter(real,model==m); if(!nrow(dd)) next
    p <- ggplot(dd,aes(x=.data[[pair[1]]],y=.data[[pair[2]]],colour=group))+geom_point(alpha=.15,size=.6)+facet_wrap(~group,ncol=3,labeller=as_labeller(group_labels))+col_scale+labs(title=model_labels[m],x=parse(text=parameter_labels[pair[1]])[[1]],y=parse(text=parameter_labels[pair[2]])[[1]])+theme_paper+theme(legend.position='none')
    save_fig(p,paste0(m,'_pairs_',n))
  }
  # Distortion, sequential weighting, isolated prior channel; pointwise uncertainty.
  curves <- list()
  for(g in unique(as.character(d$group))) {
    dd <- filter(plot_draws,model==m,group==g); ph <- dd$placeholder[1]
    defs <- list(reliability=list(x=sort(unique(c(seq(0,100,length.out=201),50,55,65))),f=function(x) 100*plogis(dd$mu_alpha*qlogis(x/100)+dd$mu_beta)),recency=list(x=1:6,f=function(x) exp(dd$mu_lambda*(x-6))))
    # Do not construct a counterfactual prior curve from placeholder parameters.
    if('mu_alpha0' %in% model_parameters[[m]] && !ph) defs$prior <- list(x=seq(.01,.99,length.out=99),f=function(x) plogis(dd$mu_alpha0*qlogis(x)+if(m==new_model) 0 else dd$mu_beta0))
    for(k in names(defs)) for(x in defs[[k]]$x) {
      v <- defs[[k]]$f(x); curves[[length(curves)+1L]] <- bind_cols(tibble(group=g,kind=k,x=x,placeholder=ph),sv(v))
    }
  }
  C <- bind_rows(curves); curve_results[[m]] <- C; save_table(C,paste0(m,'_display_curves'))
  if(SAVE_STANDALONE) for(k in unique(C$kind)) {
    cc <- filter(C,kind==k)
    p <- ggplot(cc,aes(x,median,colour=group,fill=group,linetype=placeholder))+geom_ribbon(aes(ymin=lower,ymax=upper),alpha=.12,colour=NA)+geom_line(linewidth=1)+col_scale+fill_scale+scale_linetype_manual(values=c('FALSE'='solid','TRUE'='dashed'),guide='none')+theme_paper+labs(title=switch(k,reliability=paste(model_labels[m], '– Reliability distortion'),recency=paste0(model_labels[m], ' – Sequential weighting (', '\u03bb', ')'),prior=paste(model_labels[m], '– Prior weighting channel')),x=switch(k,reliability='Stated reliability (%)',recency='Sample position',prior='Learned P(Blue)'),y=switch(k,reliability='Distorted reliability (%)',recency='Weight relative to sample 6',prior='Isolated transformed prior probability'))
    if(k %in% c('reliability','prior')) p <- p+geom_abline(slope=1,intercept=0,linetype=3)+coord_fixed()
    if(k=='reliability') p <- p+geom_point(data=filter(cc,x %in% c(50,55,65)),size=2)
    if(k=='recency') p <- p+geom_point()+scale_x_continuous(breaks=1:6)
    save_fig(p,paste0(m,'_',k),8,6)
  }
}
# Individual alpha distributions and intervals.
if(length(A)) {
  aa <- bind_rows(A) %>% mutate(group=factor(group,levels=names(groups)))
  save_table(filter(aa,!placeholder),'individual_alpha_estimates')
  for(m in unique(aa$model)) {
    d <- filter(aa,model==m); note <- proxy_note(d)
    p <- ggplot(d,aes(group,median,colour=group,fill=group))+geom_jitter(aes(shape=placeholder),width=.08,height=0,size=2)+col_scale+fill_scale+scale_shape_manual(values=c('FALSE'=16,'TRUE'=1),guide='none')+theme_paper+theme(legend.position='none')+labs(title=model_labels[m],x='Group',y=expression('Individual posterior median '*alpha))
    save_fig(p,paste0(m,'_individual_alpha_points'),9,6)
    # Distribution across participants, not the population-level posterior.
    # One value per participant: their posterior median alpha.
    dd <- d %>% filter(!placeholder, is.finite(median))
    if(nrow(dd)) {
      density_data <- dd %>% group_by(group) %>%
        filter(n() >= 2L, n_distinct(median) >= 2L) %>% ungroup()
      p <- ggplot(dd,aes(median,colour=group,fill=group))+
        geom_density(data=density_data,alpha=.15,linewidth=1,adjust=1)+
        geom_rug(sides='b',alpha=.55,linewidth=.5)+
        geom_vline(xintercept=1,linetype=3,colour='grey40')+
        col_scale+fill_scale+theme_paper+
        labs(title=model_labels[m],x=expression('Individual posterior median '*alpha),y='Density')
      save_fig(p,paste0(m,'_individual_alpha_distribution'),10,6)
      p <- ggplot(dd,aes(median,fill=group))+
        geom_histogram(binwidth=.5,boundary=0,colour='white')+
        geom_vline(xintercept=1,linetype=3,colour='grey40')+
        facet_wrap(~group,ncol=2,labeller=as_labeller(group_labels))+
        fill_scale+theme_paper+theme(legend.position='none')+
        labs(title=model_labels[m],x=expression('Individual posterior median '*alpha),y='Number of participants')
      save_fig(p,paste0(m,'_individual_alpha_histograms'),10,9)
    }
    d <- d %>% group_by(group) %>% arrange(median,.by_group=TRUE) %>% mutate(rank=row_number()) %>% ungroup()
    p <- ggplot(d,aes(rank,median,colour=group,shape=placeholder))+geom_linerange(aes(ymin=lower,ymax=upper),alpha=.6)+geom_point(size=2)+facet_wrap(~group,scales='free_x',labeller=as_labeller(group_labels))+col_scale+scale_shape_manual(values=c('FALSE'=16,'TRUE'=1),guide='none')+theme_paper+theme(legend.position='none')+labs(title=model_labels[m],x='Participant (ordered)',y=expression(alpha))
    save_fig(p,paste0(m,'_individual_alpha_intervals'))
  }
}
# Posterior correlations for requested pairs; genuine fits only.
correlations <- list()
for(key in names(D)) {
  d <- D[[key]];if(any(d$placeholder)) next
  for(pair in list(c('mu_alpha0','mu_delta'),c('mu_alpha0','mu_beta0'),c('mu_alpha','mu_beta'),c('mu_alpha','mu_lambda'))) {
    if(!all(pair %in% names(d))) next
    correlations[[length(correlations)+1L]] <- tibble(group=d$group[1],model=d$model[1],parameter1=pair[1],parameter2=pair[2],correlation=cor(d[[pair[1]]],d[[pair[2]]]))
  }
}
save_table(bind_rows(correlations),'posterior_pair_correlations')
# Direct with/without beta0 figure, including explicitly labelled ET placeholder.
cs <- PS %>% filter(model %in% c(old_model,new_model),parameter %in% c('mu_alpha0','ratio')) %>% mutate(model=factor(model,levels=c(old_model,new_model)))
if(nrow(cs)) {
  p <- ggplot(cs,aes(group,median,colour=model,shape=placeholder,group=model))+geom_linerange(aes(ymin=lower,ymax=upper,linetype=placeholder),position=position_dodge(.5),linewidth=.9)+geom_point(position=position_dodge(.5),size=3)+facet_wrap(~parameter,scales='free_y',labeller=lab)+scale_colour_manual(values=c('#333333','#377EB8'),labels=expression('With '*beta[0],'Without '*beta[0]))+scale_shape_manual(values=c('FALSE'=16,'TRUE'=1),guide='none')+scale_linetype_manual(values=c('FALSE'='solid','TRUE'='dashed'),guide='none')+geom_hline(data=filter(ref_df,parameter=='ratio'),aes(yintercept=reference),inherit.aes=FALSE,linetype=3)+theme_paper+labs(x='Group',y='Posterior median (95% CrI)')
  if(any(cs$placeholder)) p <- p + labs(caption='ET without beta0: provisional display using with-beta0 fit, not a new estimate.')
  save_fig(p,'alpha0_and_ratio_with_without_beta0',10,6)
}
# LOO comparisons; identical observation counts and available metadata checked.
# Missing metadata or saved LOO without explicit ordering is flagged provisional.
loo_scores <- list(); loo_comparisons <- list(); pareto <- list()
for(key in names(L)) {
  z <- L[[key]]; parts <- strsplit(key,'/',fixed=TRUE)[[1]]; obj <- z$loo
  k <- loo::pareto_k_values(obj); threshold <- if(is.finite(z$draws)&&z$draws>10) min(.7,1-1/log10(z$draws)) else .7
  loo_scores[[key]] <- tibble(group=parts[1],model=parts[2],elpd_loo=obj$estimates['elpd_loo','Estimate'],se_elpd=obj$estimates['elpd_loo','SE'],p_loo=obj$estimates['p_loo','Estimate'],looic=obj$estimates['looic','Estimate'],n_obs=nrow(obj$pointwise),n_bad_k=sum(!is.finite(k)|k>threshold),max_k=max(k),source=z$source,order_verified=z$order_verified)
  pareto[[key]] <- tibble(group=parts[1],model=parts[2],observation=seq_along(k),pareto_k=k,threshold=threshold)
}
for(g in names(groups)) {
  keys <- names(L)[startsWith(names(L),paste0(g,'/'))]
  if(g %in% c('IU','IA','EU')) {
    if(paste(g,'learning_2channels',sep='/') %in% keys) keys <- setdiff(keys,paste(g,old_model,sep='/'))
  }
  if(length(keys)<2) next
  zz <- L[keys]; if(length(unique(vapply(zz,function(x) nrow(x$loo$pointwise),integer(1))))!=1) {record_issue(g,'all','LOO comparison','Different observation counts');next}
  mm <- lapply(zz,function(x) x$metadata); mm <- Filter(Negate(is.null),mm)
  fields <- c('subject','trial','choice','samples','colours','reliabilities')
  if(length(mm)>1 && !all(vapply(mm,function(x) all(fields %in% names(x))&&isTRUE(all.equal(x[fields],mm[[1]][fields],check.attributes=FALSE)),logical(1)))) {record_issue(g,'all','LOO comparison','Observation metadata disagree');next}
  verified <- length(mm)==length(zz)&&all(vapply(zz,function(x) isTRUE(x$order_verified),logical(1)))
  objs <- setNames(lapply(zz,function(x)x$loo),sub('^[^/]+/','',keys))
  cc <- safe(loo::loo_compare(objs),g,'all','LOO comparison');if(is.null(cc)) next
  comp <- as.data.frame(cc) %>% rownames_to_column('model') %>% mutate(group=g,order_verified=verified)
  score <- bind_rows(loo_scores) %>% filter(group==g) %>% select(model,group,elpd_loo,se_elpd,p_loo,looic,n_bad_k,max_k)
  extra <- setdiff(names(score),names(comp))
  if(length(extra)) comp <- left_join(comp,select(score,model,group,all_of(extra)),by=c('model','group'))
  loo_comparisons[[g]] <- comp
}
save_table(bind_rows(loo_scores),'loo_scores');save_table(bind_rows(pareto),'loo_pareto_k');save_table(bind_rows(loo_comparisons),'loo_comparison')
# ==============================================================================
# 20. COMPLETE ORIGINAL PUBLICATION FIGURES AND SUPPLEMENTARY PLOTS
# ==============================================================================

publication_theme <- function(base_size = 16) {
  theme_bw(base_size = base_size) +
    theme(panel.grid.minor = element_blank(),
          axis.title = element_text(size = base_size),
          axis.text = element_text(size = base_size - 2),
          legend.position = "bottom", legend.title = element_blank(),
          strip.text = element_text(size = base_size - 1))
}
plot_labeller <- labeller(parameter = as_labeller(parameter_plot_labels, label_parsed))

# Figure 4 and individual panels, plus the close-up of prior models.
if (length(loo_comparisons)) {
  comparison <- bind_rows(loo_comparisons) %>%
    mutate(group = factor(group, levels = names(groups)),
           model = factor(model, levels = names(model_labels)))
  make_loo_plot <- function(data, title = NULL) {
    ggplot(data, aes(x = model, y = elpd_diff, fill = group)) +
      geom_hline(yintercept = 0, linetype = "dashed") +
      geom_col(width = .78, colour = "#252525", linewidth = .25) +
      geom_errorbar(aes(ymin = elpd_diff - se_diff, ymax = elpd_diff + se_diff),
                    width = .17, linewidth = .5) +
      facet_wrap(~group, nrow = 1, scales = "free_x",
                 labeller = as_labeller(group_labels)) +
      scale_x_discrete(labels = model_labels) +
      scale_fill_manual(values = group_cols) +
      labs(
        x = NULL,
        y = "ELPD difference from best available model",
        title = title,
        subtitle = if (
          !catalogue$exists[catalogue$group == "ET" &
                            catalogue$model == new_model]
        ) "ET no-beta0 fit pending" else NULL
      ) +
      publication_theme() +
      theme(
        legend.position = "none",
        axis.text.x = element_text(angle = 45, hjust = 1)
      )
  }
  save_fig(make_loo_plot(comparison, "LOO model comparison"), "Figure_4_LOO_model_comparison", 19, 7.3)
  if (SAVE_STANDALONE) for (g in names(groups)) {
    one_group <- filter(comparison, group == g)
    if (nrow(one_group)) save_fig(make_loo_plot(one_group), paste0("Figure_4_", g, "_LOO"), 8, 6)
  }
  zoom <- filter(comparison, model %in% c("learning_2channels", old_model, new_model))
  if (nrow(zoom)) save_fig(make_loo_plot(zoom), "Supplement_LOO_prior_models", 17, 6.5)
  
}

# Preserve the full original plot set for every fitted model.
for (m in names(model_labels)) {
  all_draws_long <- filter(display_long, model == m)
  all_summary <- filter(PS, model == m)
  if (!nrow(all_draws_long)) next
  note <- proxy_note(all_draws_long)
  reference_df <- filter(ref_df, parameter %in% unique(all_draws_long$parameter))
  prefix <- paste0(m, "_")
  
  # Standalone intervals and densities, retaining original figure categories.
  if (SAVE_STANDALONE) for (par in unique(as.character(all_summary$parameter))) {
    d <- filter(all_draws_long, parameter == par)
    ss <- filter(all_summary, parameter == par)
    rr <- filter(reference_df, parameter == par)
    p_density <- ggplot(d, aes(x = value, colour = group, fill = group, linetype = placeholder)) +
      geom_density(alpha = .12, linewidth = 1) +
      geom_vline(data = rr, aes(xintercept = reference), inherit.aes = FALSE, linetype = "dashed") +
      scale_colour_manual(values = group_cols, labels = group_labels) +
      scale_fill_manual(values = group_cols, labels = group_labels) +
      scale_linetype_manual(values = c("FALSE" = "solid", "TRUE" = "dashed"), guide = "none") +
      labs(x = parse(text = parameter_plot_labels[par])[[1]], y = "Posterior density") +
      publication_theme() + guides(fill = "none")
    save_fig(p_density, paste0(prefix, par, "_posterior_density"), 9, 6)
    p_interval <- ggplot(ss, aes(x = group, y = median, colour = group, shape = placeholder)) +
      geom_hline(data = rr, aes(yintercept = reference), inherit.aes = FALSE, linetype = "dashed") +
      geom_linerange(aes(ymin = lower, ymax = upper, linetype = placeholder), linewidth = .8) +
      geom_point(size = 3) + scale_colour_manual(values = group_cols) +
      scale_shape_manual(values = c("FALSE" = 16, "TRUE" = 1), guide = "none") +
      scale_linetype_manual(values = c("FALSE" = "solid", "TRUE" = "dashed"), guide = "none") +
      labs(x = NULL, y = "Population median", title = parse(text = parameter_plot_labels[par])[[1]]) +
      publication_theme() + theme(legend.position = "none")
    save_fig(p_interval, paste0(prefix, par, "_population_median"), 8, 6)
  }
  
  # Figure 6: original belief updating / prior weighting / response bias panel.
  # Include the relative prior weighting ratio; beta0 only when estimated.
  figure6_parameters <- c("mu_delta", "mu_alpha0", "mu_beta0", "ratio")
  ss <- filter(all_summary, parameter %in% figure6_parameters)
  if (SAVE_STANDALONE && nrow(ss)) {
    p6 <- ggplot(ss, aes(group, median, colour = group, shape = placeholder)) +
      geom_hline(data = filter(reference_df, parameter %in% figure6_parameters), aes(yintercept = reference), inherit.aes = FALSE, linetype = "dashed") +
      geom_linerange(aes(ymin = lower, ymax = upper, linetype = placeholder), linewidth = .85) +
      geom_point(size = 3) + facet_wrap(~parameter, scales = "free_y", nrow = 1, labeller = plot_labeller) +
      scale_colour_manual(values = group_cols, labels = group_labels) +
      scale_shape_manual(values = c("FALSE" = 16, "TRUE" = 1), guide = "none") +
      scale_linetype_manual(values = c("FALSE" = "solid", "TRUE" = "dashed"), guide = "none") +
      labs(x = NULL, y = "Population median") + publication_theme() + theme(legend.position = "none")
    save_fig(p6, paste0(prefix, "Figure_6_prior_and_learning"), 16, 6)
  }
  
  # All between-group contrasts and those whose 95% CrI excludes zero.
  if (SAVE_EXTRA_DIAGNOSTIC_PLOTS && nrow(contrast_table)) {
    cc <- filter(contrast_table, model == m) %>% mutate(contrast = paste(group1, group2, sep = " - "))
    for (subset_name in c("all", "credible")) {
      dd <- if (subset_name == "credible") filter(cc, CrI_excludes_zero) else cc
      if (!nrow(dd)) next
      p_contrasts <- ggplot(dd, aes(x = median, y = contrast)) +
        geom_vline(xintercept = 0, linetype = "dashed", colour = "#555555") +
        geom_segment(aes(x = lower, xend = upper, yend = contrast, colour = CrI_excludes_zero), linewidth = .72) +
        geom_point(aes(colour = CrI_excludes_zero), size = 2.2) +
        scale_colour_manual(values = c("FALSE" = "#777777", "TRUE" = "#226C79")) +
        facet_wrap(~parameter, scales = "free_x", ncol = 3, labeller = plot_labeller) +
        labs(x = "Difference in population medians (posterior median and 95% CrI)", y = "First group minus second group") + publication_theme()
      save_fig(p_contrasts, paste0(prefix, "Supplement_", subset_name, "_group_contrasts"), 17, 11)
    }
  }
  
  # Figure 5: original combined reliability and sequential weighting panels.
  curves <- curve_results[[m]]
  rel <- filter(curves, kind == "reliability")
  rel_points <- filter(rel, x %in% c(50, 55, 65))
  seqw <- filter(curves, kind == "recency")
  p5a <- ggplot(rel, aes(x = x, y = median, colour = group, fill = group, linetype = placeholder)) +
    geom_abline(slope = 1, intercept = 0, linetype = "dashed", colour = "#4A4A4A") +
    geom_ribbon(aes(ymin = lower, ymax = upper), alpha = .10, colour = NA) +
    geom_line(linewidth = 1.05) +
    geom_errorbar(data = rel_points, aes(ymin = lower, ymax = upper), width = 1, show.legend = FALSE) +
    geom_point(data = rel_points, size = 2.4, show.legend = FALSE) +
    scale_colour_manual(values = group_cols, labels = group_labels) +
    scale_fill_manual(values = group_cols, labels = group_labels) +
    scale_linetype_manual(values = c("FALSE" = "solid", "TRUE" = "dashed"), guide = "none") +
    coord_fixed() + labs(title = paste(model_labels[m], '– Reliability distortion'), x = "Stated reliability (%)", y = "Distorted reliability (%)") +
    publication_theme() + guides(fill = "none")
  p5b <- ggplot(seqw, aes(x = x, y = median, colour = group, fill = group, linetype = placeholder)) +
    geom_hline(yintercept = 1, linetype = "dashed", colour = "#4A4A4A") +
    geom_ribbon(aes(ymin = lower, ymax = upper), alpha = .10, colour = NA) +
    geom_line(linewidth = 1.05) + geom_point(size = 2) +
    scale_colour_manual(values = group_cols, labels = group_labels) +
    scale_fill_manual(values = group_cols, labels = group_labels) +
    scale_linetype_manual(values = c("FALSE" = "solid", "TRUE" = "dashed"), guide = "none") +
    scale_x_continuous(breaks = 1:6) +
    labs(title = paste0(model_labels[m], ' – Sequential weighting (', '\u03bb', ')'), x = "Sample position", y = "Weight relative to sample 6") +
    publication_theme() + guides(fill = "none")
  if (SAVE_STANDALONE || !requireNamespace("patchwork", quietly = TRUE)) {
    save_fig(p5a, paste0(prefix, "Figure_5A_reliability_distortion"), 8.5, 7)
    save_fig(p5b, paste0(prefix, "Figure_5B_sequential_weighting"), 8.5, 7)
  }
  if (requireNamespace("patchwork", quietly = TRUE)) {
    combined <- patchwork::wrap_plots(p5a, p5b, nrow = 1, guides = "collect") & theme(legend.position = "bottom")
    save_fig(combined, paste0(prefix, "Figure_5_combined"), 17, 8)
  } else message("Install patchwork for combined Figure 5; standalone panels saved.")
}

# Raw hierarchical location and scale posteriors, in separate PNGs.
# Genuine fits only. Raw indices retained to avoid assuming the old models'
# Stan parameter order. The instructed-prior models use the supplied order.
if (length(H)) {
  hierarchical <- bind_rows(H) %>%
    mutate(group = factor(group, levels = names(groups)))
  for (m in names(model_labels)) {
    hh <- filter(hierarchical, model == m)
    if (!nrow(hh)) next
    for (kind in c("mu", "sigma")) {
      if (kind == "mu" && !SAVE_MU_POSTERIORS) next
      if (kind == "sigma" && !SAVE_SIGMA_POSTERIORS) next
      dd <- hh %>% filter(startsWith(parameter, paste0(kind, "_pr[")))
      if (!nrow(dd)) next
      raw_order <- if (m == old_model) {
        c("alpha", "beta", "lambda", "alpha[0]", "beta[0]", "delta")
      } else if (m == new_model) {
        c("alpha", "beta", "lambda", "alpha[0]", "delta")
      } else NULL
      facet_labels <- NULL
      if (!is.null(raw_order)) {
        facet_labels <- setNames(
          paste0(kind, "(", raw_order, ")"),
          paste0(kind, "_pr[", seq_along(raw_order), "]")
        )
      }
      facet_labeller <- if (is.null(facet_labels)) label_value else
        as_labeller(facet_labels, default = label_parsed)
      pp <- ggplot(dd, aes(value, colour = group, fill = group)) +
        geom_density(alpha = .12, linewidth = .8) +
        facet_wrap(~parameter, scales = "free", ncol = 3,
                   labeller = facet_labeller) +
        col_scale + fill_scale + guides(fill = "none") + theme_paper +
        labs(title = paste(model_labels[m], ifelse(kind == 'sigma', '– raw hierarchical scale parameters', '– raw hierarchical location parameters')),
             x = if (kind == "mu") "Population location (raw scale)" else
               "Between-participant variability (raw scale)",
             y = "Posterior density")
      save_fig(pp, paste0(m, "_", kind, "_posteriors"), 12, 7)
    }
  }
}


# ==============================================================================
# FULL PAIRS MATRICES (layout from the second supplied script)
# ==============================================================================
# Group-level: each point is a joint posterior draw of population medians.
# Participant-level: each point is a participant's posterior MEAN, as in
# the supplied example. These are separate analyses, not interchangeable.
# No p-values or fitted regression lines for autocorrelated MCMC draws.
full_model_labels <- c(simple='Basic',learning='Learning',learning_2channels='Prior Weighting',learning_2channel_instr='Instructed Prior',learning_2channels_instr_nobeta0='Instructed Prior without beta0')
all_pair_stats <- function(d, pars, participant=FALSE) {
  out <- list()
  for(g in names(groups)) for(pair in combn(pars,2,simplify=FALSE)) {
    a <- d[d$group==g,c(pair[1],pair[2]),drop=FALSE]
    x <- a[[1]]; y <- a[[2]]; ok <- is.finite(x)&is.finite(y); x<-x[ok]; y<-y[ok]
    valid <- length(x)>2 && sd(x)>0 && sd(y)>0
    rr <- if(valid) cor(x,y) else NA_real_
    pp <- if(valid && participant) cor.test(x,y,method='pearson')$p.value else NA_real_
    out[[length(out)+1L]] <- tibble(group=g,parameter1=pair[1],parameter2=pair[2],n=length(x),r=rr,p=pp)
  }
  z <- bind_rows(out)
  if(participant) z <- z %>% mutate(p_BH=p.adjust(p,'BH'),p_used=if(PARTICIPANT_P_ADJUST=='BH') p_BH else p)
  z
}
finite_range <- function(x) {
  x<-x[is.finite(x)]; if(!length(x)) return(c(0,1))
  lim<-range(x); if(diff(lim)==0) lim<-lim+c(-.5,.5)
  lim+c(-1,1)*diff(lim)*.04
}
full_pairs <- function(d,pars,stats,m,participant=FALSE) {
  k<-length(pars); if(k<2) return(invisible(NULL))
  suffix<-if(participant) 'participant_pairs_matrix' else 'population_posterior_pairs_matrix'
  path<-file.path(figure_dir,paste0(m,'_',suffix,'.png'))
  message('Saving figure: ',basename(path))
  png(path,width=max(9,k*2.2),height=max(8,k*2.05+1),units='in',res=300,bg='white')
  on.exit(dev.off(),add=TRUE)
  layout(rbind(matrix(seq_len(k*k),k,k,byrow=TRUE),rep(k*k+1,k)),heights=c(rep(1,k),.45))
  par(oma=c(.5,1.2,3,0))
  ranges<-setNames(lapply(pars,function(v) finite_range(d[[v]])),pars)
  for(i in seq_len(k)) for(j in seq_len(k)) {
    xvar<-pars[j]; yvar<-pars[i]
    par(mar=c(1.65,1.85,1.25,.3),mgp=c(1,.25,0),tcl=-.15)
    if(i==j) {
      dl<-lapply(names(groups),function(g) {
        x<-d[[xvar]][d$group==g]; x<-x[is.finite(x)]
        if(length(x)>1 && sd(x)>0) density(x,n=256) else NULL
      }); names(dl)<-names(groups)
      ymax<-max(1e-6,vapply(dl,function(z) if(is.null(z)) 0 else max(z$y),numeric(1)))
      plot(NA,xlim=ranges[[xvar]],ylim=c(0,ymax*1.06),axes=FALSE,xlab='',ylab='')
      for(g in names(groups)) {
        z<-dl[[g]]
        if(!is.null(z)) {polygon(c(z$x,rev(z$x)),c(z$y,rep(0,length(z$y))),col=adjustcolor(group_cols[g],.10),border=NA); lines(z$x,z$y,col=group_cols[g],lwd=2)}
        else {x<-d[[xvar]][d$group==g]; x<-x[is.finite(x)]; if(length(x)) abline(v=x[1],col=group_cols[g],lwd=2)}
      }
    } else if(i>j) {
      plot(NA,xlim=ranges[[xvar]],ylim=ranges[[yvar]],axes=FALSE,xlab='',ylab='')
      for(g in names(groups)) {
        a<-d[d$group==g,,drop=FALSE]; x<-a[[xvar]]; y<-a[[yvar]]; ok<-is.finite(x)&is.finite(y); x<-x[ok];y<-y[ok]
        points(x,y,pch=16,cex=if(participant) .8 else .35,col=adjustcolor(group_cols[g],if(participant) .65 else .18))
        if(participant) {
          st<-stats %>% filter(group==g,(parameter1==xvar & parameter2==yvar)|(parameter1==yvar & parameter2==xvar))
          if(nrow(st)==1 && is.finite(st$p_used) && st$p_used<.05) {xx<-range(x); lines(xx,predict(lm(y~x),newdata=data.frame(x=xx)),col=group_cols[g],lwd=2)}
        }
      }
    } else {
      plot(NA,xlim=c(0,1),ylim=c(0,1),axes=FALSE,xlab='',ylab='')
      yy<-seq(.86,.14,length.out=length(groups))
      for(gi in seq_along(groups)) {
        g<-names(groups)[gi]; st<-stats %>% filter(group==g,(parameter1==xvar & parameter2==yvar)|(parameter1==yvar & parameter2==xvar))
        label<-if(nrow(st)==1 && is.finite(st$r)) sprintf('%s  r = %.2f',g,st$r) else paste(g,'--')
        if(participant && nrow(st)==1 && is.finite(st$p_used)) label<-paste0(label,if(st$p_used<.001) '***' else if(st$p_used<.01) '**' else if(st$p_used<.05) '*' else '')
        text(.04,yy[gi],label,adj=c(0,.5),cex=.82,font=2,col=group_cols[g])
      }
    }
    box(col='grey75')
    if(i==k) axis(1,cex.axis=.8,las=1)
    if(j==1 && i>1) axis(2,cex.axis=.8,las=1)
    if(i==1) mtext(parse(text=parameter_labels[xvar])[[1]],side=3,line=.2,cex=1.1)
    if(j==1) mtext(parse(text=parameter_labels[yvar])[[1]],side=2,line=1.05,cex=1.1)
  }
  par(mar=c(0,0,0,0)); plot.new()
  legend('center',legend=unname(group_labels[names(groups)]),col=group_cols,pch=16,lty=1,ncol=3,bty='n',cex=.95)
  mtext(paste(full_model_labels[m],if(participant) '- participant parameter estimates' else '- joint population posterior draws'),side=3,outer=TRUE,line=1.65,cex=1.25,font=2)
  mtext(if(participant) paste('One point per participant; posterior means | Lines and stars:',PARTICIPANT_P_ADJUST,'p < .05') else 'One point per joint posterior draw | Pearson r (descriptive, no significance tests)',side=3,outer=TRUE,line=.55,cex=.9)
  invisible(NULL)
}
all_cor <- participant_cor <- list()
for(m in names(model_labels)) {
  dd <- filter(real,model==m)
  if(!nrow(dd)) next
  pars <- intersect(c('mu_alpha','mu_beta','mu_delta','mu_lambda','mu_alpha0','mu_beta0'),model_parameters[[m]])
  st <- all_pair_stats(dd,pars)
  all_cor[[m]] <- mutate(st,model=m)
  safe(full_pairs(dd,pars,st,m),'all',m,'population pairs matrix')
  if(length(P)) {
    pd<-filter(bind_rows(P),model==m)
    if(nrow(pd)) {
      ps<-all_pair_stats(pd,pars,participant=TRUE)
      participant_cor[[m]]<-mutate(ps,model=m)
      safe(full_pairs(pd,pars,ps,m,participant=TRUE),'all',m,'participant pairs matrix')
    }
  }
}
save_table(bind_rows(all_cor),'all_population_posterior_pair_correlations')
if(length(P)) save_table(bind_rows(P),'participant_parameter_posterior_means')
save_table(bind_rows(participant_cor),'participant_parameter_correlations')


# Readable posterior write-up table (genuine results only).
writeup <- S %>% mutate(result = sprintf("%.3f [%.3f, %.3f]", median, lower, upper)) %>%
  select(model, group, parameter, result) %>%
  pivot_wider(names_from = parameter, values_from = result)
save_table(writeup, "population_median_writeup_all_models")
# Console output and identical plain-text report, grouped by purpose.
report <- function() {
  section <- function(title,x) {
    cat("\n",strrep('=',78),"\n",title,"\n",strrep('=',78),"\n",sep='')
    if(!nrow(x)) cat('No results available.\n') else print(as_tibble(x),n=Inf,width=Inf)
  }
  section('1. FIT AVAILABILITY (all groups and models)',catalogue %>% select(group,model,filename,exists))
  section('2. CONVERGENCE: MAIN MODEL (R-hat, ESS, divergences, E-BFMI)',filter(ov,model==ANALYSIS_MODEL) %>% mutate(max_rhat=sprintf('%.4f',max_rhat)))
  section('3. CONVERGENCE: ALL OTHER MODELS',filter(ov,model!=ANALYSIS_MODEL) %>% mutate(max_rhat=sprintf('%.4f',max_rhat)))
  section('4. FLAGGED PARAMETERS (exact diagnostic values)',if(length(diagnostics)) bind_rows(diagnostics) %>% filter(flag) %>% mutate(rhat=sprintf('%.4f',rhat)) else tibble())
  section('5. SAMPLER DIAGNOSTICS BY CHAIN',bind_rows(sampler_rows))
  section('6. MAIN MODEL: POPULATION MEDIANS [95% CrI]',filter(writeup,model==ANALYSIS_MODEL))
  section('7. OTHER MODELS: POPULATION MEDIANS [95% CrI]',filter(writeup,model!=ANALYSIS_MODEL))
  section('7b. REFERENCE VALUE COMPARISONS (alpha, beta, beta0, ratio)',reference_results)
  section('8. MAIN MODEL: BETWEEN-GROUP CONTRASTS (group1 minus group2)',filter(contrast_table,model==ANALYSIS_MODEL))
  section('9. OTHER MODELS: CONTRASTS WITH 95% CrI EXCLUDING ZERO',filter(contrast_table,model!=ANALYSIS_MODEL,CrI_excludes_zero))
  section('10. REQUESTED GROUP-LEVEL POSTERIOR CORRELATIONS (no p-values)',bind_rows(correlations))
  section('11. ALL GROUP-LEVEL POSTERIOR CORRELATIONS',bind_rows(all_cor))
  section('12. PARTICIPANT CORRELATIONS (exploratory, separate from posterior dependence)',bind_rows(participant_cor))
  if(length(A)) section('13. INDIVIDUAL ALPHA ESTIMATES: distribution across participants',bind_rows(A) %>% filter(!placeholder) %>% group_by(model,group) %>% summarise(n=n(),median_of_individual_medians=median(median),IQR=IQR(median),minimum=min(median),maximum=max(median),.groups='drop'))
  section('14. ALPHA0 AND RATIO WITH VS WITHOUT BETA0 (genuine fits only)',compare)
  section('15. LOO COMPARISON (order_verified FALSE means provisional)',bind_rows(loo_comparisons))
  section('16. LOO PARETO K AND ABSOLUTE ELPD SCORES',bind_rows(loo_scores))
  section('17. MISSING FITS AND ANALYSIS ISSUES',bind_rows(issues))
}
report_text <- capture.output(report())
cat(paste(report_text,collapse='\n'),'\n')
writeLines(report_text,file.path(output_dir,'console_results.txt'))

save_table(bind_rows(issues),'analysis_issues')
writeLines(c('ET no-beta0 placeholder disabled by default; if enabled, display only, never diagnostics, contrasts, or LOO.','Population median = transformed hierarchical location; intervals are posterior equal-tail 95% CrI.','Ratio = ratio of population medians, not median of individual ratios.','LOO is trial-level; comparisons assume matching observation order where not verified.','R-hat <= 1.01, bulk/tail ESS >= 400, zero divergences and treedepth hits, E-BFMI >= .3 are screening criteria.','Fixed rho is not an estimated parameter.','Learning delta is on the original 0–2 scale; two-channel delta is on the 0–1 scale. Interpret reference values in the context of each model.'),file.path(output_dir,'analysis_notes.txt'))
writeLines(capture.output(sessionInfo()),file.path(output_dir,'session_info.txt'))
message('Results saved in ',output_dir)
message('Full labelled console report: ',file.path(output_dir,'console_results.txt'))


















##################################################
# FIGURE 6 — POSTERIOR BOXPLOTS
##################################################

library(tidyverse)
library(patchwork)

box_parameters <- c(
  "mu_delta",
  "mu_alpha0",
  "mu_beta0",
  "ratio"
)

box_labels <- list(
  mu_delta = expression("Belief updating ("*delta*")"),
  mu_alpha0 = expression("Prior weighting ("*alpha[0]*")"),
  mu_beta0 = expression("Constant response bias ("*beta[0]*")"),
  ratio = expression("Relative prior weighting ("*alpha[0]/alpha*")")
)

box_data <- real_long %>%
  filter(
    model == "learning_2channel_instr",
    parameter %in% box_parameters
  ) %>%
  mutate(
    parameter = factor(
      parameter,
      levels = box_parameters
    ),
    group = factor(
      group,
      levels = names(groups)
    )
  )

##################################################
# POSTERIOR MEDIANS AND CREDIBLE INTERVALS
##################################################

box_summary <- box_data %>%
  group_by(parameter, group) %>%
  summarise(
    ymin = quantile(value, 0.025),
    lower = quantile(value, 0.25),
    middle = median(value),
    upper = quantile(value, 0.75),
    ymax = quantile(value, 0.975),
    .groups = "drop"
  )

##################################################
# REFERENCE LINES
##################################################

box_refs <- c(
  mu_delta = 1,
  mu_beta0 = 0,
  ratio = 1
)

##################################################
# INDIVIDUAL PANELS
##################################################

make_boxplot <- function(param) {
  
  d <- box_summary %>%
    filter(parameter == param)
  
  p <- ggplot(
    d,
    aes(x = group, fill = group)
  )
  
  if (param %in% names(box_refs)) {
    
    p <- p +
      geom_hline(
        yintercept = box_refs[[param]],
        linetype = "dashed",
        colour = "grey45",
        linewidth = 0.6
      )
  }
  
  p +
    
    geom_boxplot(
      aes(
        ymin = ymin,
        lower = lower,
        middle = middle,
        upper = upper,
        ymax = ymax
      ),
      stat = "identity",
      width = 0.65,
      linewidth = 0.5,
      colour = "grey25",
      alpha = 0.9
    ) +
    
    scale_fill_manual(
      values = group_cols,
      labels = group_labels,
      drop = FALSE
    ) +
    
    labs(
      title = box_labels[[param]],
      x = "Experimental group",
      y = "Population median",
      fill = NULL
    ) +
    
    theme_classic(base_size = 15) +
    
    theme(
      plot.title = element_text(
        size = 15,
        hjust = 0.5
      ),
      
      plot.tag = element_text(
        face = "bold",
        size = 18
      ),
      
      plot.tag.position = "topleft",
      
      axis.title = element_text(size = 16),
      
      axis.text = element_text(
        size = 13,
        colour = "black"
      ),
      
      legend.position = "bottom",
      legend.text = element_text(size = 12),
      
      plot.margin = margin(10, 15, 10, 10)
    ) +
    
    guides(
      fill = guide_legend(nrow = 2)
    )
}

##################################################
# CREATE FOUR PANELS
##################################################

p_a <- make_boxplot("mu_delta")
p_b <- make_boxplot("mu_alpha0")
p_c <- make_boxplot("mu_beta0")
p_d <- make_boxplot("ratio")

##################################################
# COMBINE INTO TWO ROWS
##################################################

p_box <- (
  (p_a | p_b) /
    (p_c | p_d)
) +
  plot_layout(
    guides = "collect"
  ) +
  plot_annotation(
    tag_levels = "A"
  ) &
  theme(
    legend.position = "bottom",
    plot.tag = element_text(
      face = "bold",
      size = 18
    )
  )

print(p_box)

##################################################
# SAVE FIGURE
##################################################

ggsave(
  filename = file.path(
    figure_dir,
    "Figure_6_posterior_boxplots_95CrI.png"
  ),
  plot = p_box,
  width = 12,
  height = 10,
  dpi = 300,
  bg = "white"
)










library(tidyverse)
library(posterior)
library(cmdstanr)

##################################################
## PATHS AND GROUPS
##################################################

project_dir <- "~/Documents/GitHub/reliable_info_bias"

fits_dir <- file.path(
  project_dir,
  "stan/results/fits/exp11_unaware"
)

groups <- tibble(
  group = c(
    "Implicit Unaware",
    "Implicit Aware",
    "Explicit Undirected",
    "Explicit True",
    "Explicit Deceptive"
  ),
  file = c(
    "learning_2channel_instr_unaware_exp11.rdata",
    "learning_2channel_instr_aware_exp11.rdata",
    "learning_2channel_instr_aware_exp12.rdata",
    "learning_2channel_instr_truthful_exp13.rdata",
    "learning_2channel_instr_deceptive_exp13.rdata"
  )
)

group_levels <- groups$group

##################################################
## INITIALISE RESULTS
##################################################

all_checks <- list()
all_draws <- list()
all_results <- list()
all_contrasts <- list()
all_individual <- list()

##################################################
## LOOP THROUGH GROUPS
##################################################

for (g in seq_len(nrow(groups))) {
  
  group_name <- groups$group[g]
  
  cat("\n====================================\n")
  cat(group_name, "\n")
  cat("====================================\n")
  
  ##################################################
  ## LOAD FIT
  ##################################################
  
  fit_file <- file.path(
    fits_dir,
    groups$file[g]
  )
  
  if (!file.exists(fit_file)) {
    stop("Missing fit: ", fit_file)
  }
  
  # Separate environment prevents objects from a
  # previous fit being accidentally reused.
  
  fit_env <- new.env()
  
  load(fit_file, envir = fit_env)
  
  if (!all(c("fit", "data_list") %in% ls(fit_env))) {
    stop("Missing fit or data_list in: ", fit_file)
  }
  
  fit <- fit_env$fit
  data_list <- fit_env$data_list
  
  N <- data_list$N
  instr <- data_list$instr
  
  stopifnot(
    length(instr) == N,
    all(instr %in% 1:4)
  )
  
  ##################################################
  ## CHECK TRUE BASE-RATE COLOUR
  ##################################################
  
  proportion_blue <- sapply(
    seq_len(N),
    function(n) {
      mean(
        data_list$feedback[
          n, seq_len(data_list$Tsubj[n])
        ]
      )
    }
  )
  
  stopifnot(
    !anyNA(proportion_blue),
    all(proportion_blue != 0.5)
  )
  
  true_colour <- if_else(
    proportion_blue > 0.5,
    "Blue",
    "Red"
  )
  
  instructed_colour <- case_when(
    instr == 1 ~ "Blue",
    instr == 2 ~ "Red",
    instr == 3 ~ "Undirected",
    instr == 4 ~ "None"
  )
  
  ##################################################
  ## CHECK INSTRUCTION CODING
  ##################################################
  
  check <- tibble(
    group = group_name,
    participant = seq_len(N),
    instruction = instr,
    instructed_colour = instructed_colour,
    proportion_blue = proportion_blue,
    true_colour = true_colour,
    truthful = case_when(
      instr %in% c(1, 2) ~
        instructed_colour == true_colour,
      TRUE ~ NA
    )
  )
  
  print(check, n = Inf)
  
  print(
    table(
      check$instructed_colour,
      check$true_colour
    )
  )
  
  # Check that the fitted group is correctly labelled
  
  if (group_name == "Explicit True") {
    
    stopifnot(
      N == 25,
      all(instr %in% c(1, 2)),
      all(check$truthful)
    )
    
  } else if (group_name == "Explicit Deceptive") {
    
    stopifnot(
      N == 24,
      all(instr %in% c(1, 2)),
      all(!check$truthful)
    )
    
  } else if (group_name == "Explicit Undirected") {
    
    stopifnot(
      N == 26,
      all(instr == 3)
    )
    
  } else if (group_name == "Implicit Aware") {
    
    stopifnot(
      N == 32,
      all(instr == 4)
    )
    
  } else if (group_name == "Implicit Unaware") {
    
    stopifnot(
      N == 20,
      all(instr == 4)
    )
  }
  
  all_checks[[g]] <- check
  
  ##################################################
  ## EXTRACT INDIVIDUAL BETA0 POSTERIOR DRAWS
  ##################################################
  
  beta0_names <- paste0(
    "params[", seq_len(N), ",5]"
  )
  
  beta0_draws <- as_draws_matrix(
    fit$draws(variables = beta0_names)
  )
  
  beta0_draws <- beta0_draws[
    , beta0_names,
    drop = FALSE
  ]
  
  ##################################################
  ## INDIVIDUAL POSTERIOR ESTIMATES
  ##################################################
  
  individual <- tibble(
    group = group_name,
    participant = seq_len(N),
    true_colour = true_colour,
    instructed_colour = instructed_colour,
    posterior_mean = colMeans(beta0_draws),
    lower_CrI = apply(
      beta0_draws, 2, quantile, 0.025
    ),
    upper_CrI = apply(
      beta0_draws, 2, quantile, 0.975
    )
  )
  
  all_individual[[g]] <- individual
  
  ##################################################
  ## DEFINE COLOUR COMPARISONS
  ##################################################
  
  comparisons <- list(
    "True base-rate colour" = true_colour
  )
  
  # Only directed groups have an instructed colour.
  
  if (all(instr %in% c(1, 2))) {
    
    comparisons[["Instructed colour"]] <-
      instructed_colour
  }
  
  ##################################################
  ## POSTERIOR MEANS BY COLOUR
  ##################################################
  
  for (comparison_name in names(comparisons)) {
    
    colour <- comparisons[[comparison_name]]
    
    stopifnot(
      any(colour == "Blue"),
      any(colour == "Red")
    )
    
    blue_draws <- rowMeans(
      beta0_draws[
        , colour == "Blue",
        drop = FALSE
      ]
    )
    
    red_draws <- rowMeans(
      beta0_draws[
        , colour == "Red",
        drop = FALSE
      ]
    )
    
    results <- tibble(
      group = group_name,
      comparison = comparison_name,
      colour = c("Blue", "Red"),
      N = c(
        sum(colour == "Blue"),
        sum(colour == "Red")
      ),
      posterior_mean = c(
        mean(blue_draws),
        mean(red_draws)
      ),
      lower_CrI = c(
        quantile(blue_draws, 0.025),
        quantile(red_draws, 0.025)
      ),
      upper_CrI = c(
        quantile(blue_draws, 0.975),
        quantile(red_draws, 0.975)
      ),
      P_positive = c(
        mean(blue_draws > 0),
        mean(red_draws > 0)
      )
    )
    
    ##################################################
    ## POSTERIOR CONTRAST: BLUE - RED
    ##################################################
    
    difference <- blue_draws - red_draws
    
    contrast <- tibble(
      group = group_name,
      comparison = comparison_name,
      contrast = "Blue - Red",
      posterior_mean = mean(difference),
      lower_CrI = quantile(
        difference, 0.025
      ),
      upper_CrI = quantile(
        difference, 0.975
      ),
      P_positive = mean(difference > 0)
    )
    
    ##################################################
    ## STORE POSTERIOR DRAWS
    ##################################################
    
    plot_data <- tibble(
      draw = seq_along(blue_draws),
      Blue = blue_draws,
      Red = red_draws
    ) %>%
      pivot_longer(
        cols = c(Blue, Red),
        names_to = "colour",
        values_to = "beta0"
      ) %>%
      mutate(
        group = group_name,
        comparison = comparison_name
      )
    
    key <- paste(
      group_name,
      comparison_name,
      sep = "_"
    )
    
    all_draws[[key]] <- plot_data
    all_results[[key]] <- results
    all_contrasts[[key]] <- contrast
  }
}

##################################################
## COMBINE RESULTS
##################################################

checks <- bind_rows(all_checks)

results <- bind_rows(all_results) %>%
  mutate(
    group = factor(group, levels = group_levels)
  )

contrasts <- bind_rows(all_contrasts) %>%
  mutate(
    group = factor(group, levels = group_levels)
  )

plot_data <- bind_rows(all_draws) %>%
  mutate(
    group = factor(group, levels = group_levels)
  )

individual <- bind_rows(all_individual) %>%
  mutate(
    group = factor(group, levels = group_levels)
  )

##################################################
## PRINT RESULTS
##################################################

cat("\nPOSTERIOR MEANS BY COLOUR\n")

print(results, n = Inf, width = Inf)

cat("\nPOSTERIOR CONTRASTS: BLUE - RED\n")

print(contrasts, n = Inf, width = Inf)

##################################################
## PLOT THEME
##################################################

colour_values <- c(
  "Blue" = "steelblue",
  "Red" = "firebrick"
)

publication_theme <- theme_classic(
  base_size = 15
) +
  theme(
    legend.position = "bottom",
    strip.background = element_rect(
      fill = "grey90",
      colour = "grey40"
    ),
    strip.text = element_text(
      face = "bold"
    ),
    axis.title = element_text(size = 16),
    axis.text = element_text(size = 13)
  )

##################################################
## FIGURE 1: TRUE BASE-RATE COLOUR
## ALL FIVE GROUPS
##################################################

p1 <- plot_data %>%
  filter(comparison == "True base-rate colour") %>%
  ggplot(
    aes(
      x = beta0,
      colour = colour,
      fill = colour
    )
  ) +
  geom_density(
    alpha = 0.15,
    linewidth = 1
  ) +
  geom_vline(
    xintercept = 0,
    linetype = "dashed"
  ) +
  facet_wrap(
    ~ group,
    nrow = 1
  ) +
  scale_colour_manual(values = colour_values) +
  scale_fill_manual(values = colour_values) +
  labs(
    x = expression(beta[0]),
    y = "Posterior density",
    colour = "True base-rate colour",
    fill = "True base-rate colour"
  ) +
  publication_theme

print(p1)

##################################################
## FIGURE 2: INSTRUCTED COLOUR
## EXPLICIT TRUE AND DECEPTIVE
##################################################

p2 <- plot_data %>%
  filter(comparison == "Instructed colour") %>%
  ggplot(
    aes(
      x = beta0,
      colour = colour,
      fill = colour
    )
  ) +
  geom_density(
    alpha = 0.15,
    linewidth = 1
  ) +
  geom_vline(
    xintercept = 0,
    linetype = "dashed"
  ) +
  facet_wrap(
    ~ group,
    nrow = 1
  ) +
  scale_colour_manual(values = colour_values) +
  scale_fill_manual(values = colour_values) +
  labs(
    x = expression(beta[0]),
    y = "Posterior density",
    colour = "Instructed colour",
    fill = "Instructed colour"
  ) +
  publication_theme

print(p2)

##################################################
## FIGURE 3: INDIVIDUAL BETA0 ESTIMATES
## ALL FIVE GROUPS
##################################################

p3 <- ggplot(
  individual,
  aes(
    x = true_colour,
    y = posterior_mean,
    colour = true_colour
  )
) +
  geom_hline(
    yintercept = 0,
    linetype = "dashed"
  ) +
  geom_pointrange(
    aes(
      ymin = lower_CrI,
      ymax = upper_CrI
    ),
    position = position_jitter(
      width = 0.12,
      height = 0,
      seed = 123
    ),
    alpha = 0.7,
    linewidth = 0.4
  ) +
  facet_wrap(
    ~ group,
    nrow = 1
  ) +
  scale_colour_manual(values = colour_values) +
  labs(
    x = "True base-rate colour",
    y = expression(beta[0])
  ) +
  publication_theme +
  theme(legend.position = "none")

print(p3)

##################################################
## FIGURE 4: INDIVIDUAL BETA0 ESTIMATES
## BY INSTRUCTED COLOUR
##################################################

p4 <- individual %>%
  filter(
    group %in% c(
      "Explicit True",
      "Explicit Deceptive"
    )
  ) %>%
  ggplot(
    aes(
      x = instructed_colour,
      y = posterior_mean,
      colour = instructed_colour
    )
  ) +
  geom_hline(
    yintercept = 0,
    linetype = "dashed"
  ) +
  geom_pointrange(
    aes(
      ymin = lower_CrI,
      ymax = upper_CrI
    ),
    position = position_jitter(
      width = 0.12,
      height = 0,
      seed = 123
    ),
    alpha = 0.7,
    linewidth = 0.5
  ) +
  facet_wrap(
    ~ group,
    nrow = 1
  ) +
  scale_colour_manual(values = colour_values) +
  labs(
    x = "Instructed colour",
    y = expression(beta[0])
  ) +
  publication_theme +
  theme(legend.position = "none")

print(p4)

##################################################
## CONTRAST OF CONTRASTS
## EXPLICIT DECEPTIVE VS EXPLICIT TRUE
##################################################

instruction_differences <- plot_data %>%
  filter(comparison == "Instructed colour") %>%
  select(group, draw, colour, beta0) %>%
  pivot_wider(
    names_from = colour,
    values_from = beta0
  ) %>%
  mutate(difference = Blue - Red) %>%
  select(group, draw, difference) %>%
  pivot_wider(
    names_from = group,
    values_from = difference
  )

difference_between_groups <-
  instruction_differences$`Explicit Deceptive` -
  instruction_differences$`Explicit True`

interaction_contrast <- tibble(
  contrast = "(ED Blue - Red) - (ET Blue - Red)",
  posterior_mean = mean(difference_between_groups),
  lower_CrI = quantile(
    difference_between_groups, 0.025
  ),
  upper_CrI = quantile(
    difference_between_groups, 0.975
  ),
  P_positive = mean(
    difference_between_groups > 0
  )
)

cat("\nDIFFERENCE IN INSTRUCTION EFFECT\n")

print(interaction_contrast, width = Inf)

##################################################
## SAVE FIGURES
##################################################

output_dir <- file.path(
  project_dir,
  "stan/results/beta0_by_colour"
)

dir.create(
  output_dir,
  recursive = TRUE,
  showWarnings = FALSE
)

ggsave(
  file.path(output_dir, "beta0_true_colour.png"),
  p1, width = 16, height = 4.5, dpi = 300
)

ggsave(
  file.path(output_dir, "beta0_instructed_colour.png"),
  p2, width = 9, height = 5, dpi = 300
)

ggsave(
  file.path(output_dir, "beta0_individual_true_colour.png"),
  p3, width = 16, height = 5, dpi = 300
)

ggsave(
  file.path(output_dir, "beta0_individual_instructed_colour.png"),
  p4, width = 9, height = 5, dpi = 300
)