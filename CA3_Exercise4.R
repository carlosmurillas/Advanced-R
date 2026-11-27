# CA3 - Exercise 3
# Carlos Murillas (24124079)

# Data: y is the response, x1, x2, x3 are the predictors
df <- with(mtcars, data.frame(y = mpg, x1 = disp, x2 = hp, x3 = wt))

# Negative log-likelihood for the linear regression model, in terms of the residuals
nll_lm <- function(data, par) {
  y     <- data$y
  X     <- cbind(1, as.matrix(data[, -1]))
  beta  <- par[-length(par)]   # first 4 elements of par
  sigma <- par[length(par)]    # last element of par
  eps   <- y - X %*% beta
  -sum(dnorm(eps, mean = 0, sd = sigma, log = TRUE))
}

# MLEs of beta and sigma using optim()
init  <- c(mean(df$y), 0, 0, 0, 1)
theta <- optim(par = init, fn = nll_lm, data = df, method = "L-BFGS-B",
               lower = c(-100, -0.59, -0.83, -60, 1e-08),
               upper = c( 100,  0.59,  0.83,  60, 6.03),
               control = list(maxit = 1000))
theta$par
theta$value
theta$convergence

# beta hat using matrix operations
X <- cbind(1, as.matrix(df[, -1]))
y <- df$y
beta_hat <- solve(t(X) %*% X) %*% t(X) %*% y

cat(sprintf("%-40s", "Beta hat from optim():"),
    round(theta$par[1:4], 6), "\n")
cat(sprintf("%-40s", "Beta hat from matrix operations:"),
    round(drop(beta_hat), 6), "\n")

# sigma hat using matrix operations (residual degrees of freedom)
n  <- nrow(X)
p  <- ncol(X)
Xb <- X %*% beta_hat
sigma_hat <- sqrt(drop(crossprod(y - Xb)) / (n - p))

cat(sprintf("%-40s", "Sigma hat from optim() (MLE):"),
    round(theta$par[5], 6), "\n")
cat(sprintf("%-40s", "Sigma hat from matrix operations:"),
    round(sigma_hat, 6), "\n")

# Standard errors of the regression coefficients using optim()
theta <- optim(par = init, fn = nll_lm, data = df, method = "L-BFGS-B",
               lower = c(-100, -0.59, -0.83, -60, 1e-08),
               upper = c( 100,  0.59,  0.83,  60, 6.03),
               control = list(maxit = 1000), hessian = TRUE)

se <- sqrt(diag(solve(theta$hessian)))[1:4]
names(se) <- c("beta0", "beta1", "beta2", "beta3")
se
#EXERCISE 4 estimated residuals  using lm()

fit <- lm(y ~ x1 + x2 + x3, data = df)
coef(fit)     
sigma(fit)    