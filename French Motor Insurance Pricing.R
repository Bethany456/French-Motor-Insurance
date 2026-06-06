# French Motor Insurance Pricing
# Bethany Hadassah Anand

rm(list = ls())

if(!require(tidyverse)) install.packages("tidyverse", repos = "https://cloud.r-project.org")
if(!require(caret)) install.packages("caret", repos = "https://cloud.r-project.org")
if(!require(xgboost)) install.packages("xgboost", repos = "https://cloud.r-project.org")
if(!require(kaggle)) install.packages("kaggle", repos = "https://cloud.r-project.org")

library(tidyverse)
library(caret)
library(xgboost)

dataset_zip <- "fremtpl2-french-motor-tpl-insurance-claims.zip"

if(!file.exists(dataset_zip)) {
  
  if(Sys.which("kaggle") == "") {
    stop(
      "Kaggle API is not installed.\n",
      "Install it with: pip install kaggle\n",
      "and configure your kaggle.json credentials."
    )
  }
  
  system(
    paste(
      "kaggle datasets download -d",
      "karansarpal/fremtpl2-french-motor-tpl-insurance-claims"
    )
  )
}

if(!file.exists("freMTPL2freq.csv") ||
   !file.exists("freMTPL2sev.csv")) {
  
  unzip(dataset_zip)
}

# 1. Import Data

# Frequency dataset
freMTPL2freq <- read_csv("freMTPL2freq.csv")

# Severity dataset
freMTPL2sev  <- read_csv("freMTPL2sev.csv")

# Aggregate claim amounts by policy (some policies have multiple claims)
sev_agg <- freMTPL2sev %>%
  group_by(IDpol) %>%
  summarise(ClaimAmount = sum(ClaimAmount), .groups = "drop")

# Merge datasets: retain all 678,013 policies; assign 0 to policies with no claims
full_data <- freMTPL2freq %>%
  left_join(sev_agg, by = "IDpol") %>%
  mutate(ClaimAmount = replace_na(ClaimAmount, 0))

# 2. Data Cleaning and Partitioning

full_data <- full_data %>%
  mutate(
    ClaimNb  = pmin(ClaimNb, 4),    
    Exposure = pmin(Exposure, 1),    
    VehGas   = as.factor(VehGas),
    VehBrand = as.factor(VehBrand),
    Region   = as.factor(Region),
    Area     = as.factor(Area)
  )

# Reproducible
set.seed(42)

train_index <- createDataPartition(full_data$ClaimNb,
                                   p    = 0.8,
                                   list = FALSE)

train_data <- full_data[train_index, ]   
test_data  <- full_data[-train_index, ]  

# Severity subsets: 
train_sev <- train_data %>% filter(ClaimAmount > 0)  
test_sev  <- test_data  %>% filter(ClaimAmount > 0)  

# Remove intermediate objects no longer needed
rm(freMTPL2freq, freMTPL2sev, sev_agg, train_index)

# 3. Evaluation Functions

# Root Mean Squared Error
rmse <- function(actual, predicted) {
  sqrt(mean((actual - predicted)^2))
}

# Poisson deviance
poisson_deviance <- function(actual, predicted) {
  2 * mean(ifelse(actual == 0,
                  predicted,
                  actual * log(actual / predicted) - (actual - predicted)))
}

# Gamma deviance
gamma_deviance <- function(actual, predicted) {
  2 * mean((actual - predicted) / predicted - log(actual / predicted))
}

# 4. Baseline Model: Global Mean

# Frequency

# Predict the training mean claim count for every test policy
baseline_freq      <- mean(train_data$ClaimNb)
pred_freq_baseline <- rep(baseline_freq, nrow(test_data))

RMSE1     <- rmse(test_data$ClaimNb, pred_freq_baseline)
Poss_Dev1 <- poisson_deviance(test_data$ClaimNb, pred_freq_baseline)
RMSE1
Poss_Dev1

# Severity 

# Predict the training mean claim amount for every policy in the severity test set
baseline_sev      <- mean(train_sev$ClaimAmount)
pred_sev_baseline <- rep(baseline_sev, nrow(test_sev))

RMSE2     <- rmse(test_sev$ClaimAmount, pred_sev_baseline)
Gamm_Dev1 <- gamma_deviance(test_sev$ClaimAmount, pred_sev_baseline)
RMSE2
Gamm_Dev1

# Premium
# Premium = frequency x severity; constant for all policies under the baseline
baseline_prem      <- baseline_freq * baseline_sev
pred_prem_baseline <- rep(baseline_prem, nrow(test_data))

RMSE3 <- rmse(test_data$ClaimAmount, pred_prem_baseline)
RMSE3

# 5. Generalised Linear Models (GLMs)

# Frequency 
freq_glm <- glm(ClaimNb ~ VehPower + VehAge + DrivAge + BonusMalus +
                  VehBrand + VehGas + Area + Density + Region +
                  offset(log(Exposure)),
                data   = train_data,
                family = poisson())

# Stepwise selection 
freq_glm_step <- step(freq_glm, direction = "both")
summary(freq_glm_step)

pred_freq_glm <- predict(freq_glm_step, newdata = test_data, type = "response")

RMSE4     <- rmse(test_data$ClaimNb, pred_freq_glm)
Poss_Dev2 <- poisson_deviance(test_data$ClaimNb, pred_freq_glm)
AIC1      <- AIC(freq_glm_step)
RMSE4
Poss_Dev2
AIC1

# Severity
sev_glm <- glm(ClaimAmount ~ VehPower + VehAge + DrivAge + BonusMalus +
                 VehBrand + VehGas + Area + Density + Region,
               data   = train_sev,
               family = Gamma(link = "log"))

# Stepwise selection 
sev_glm_step <- step(sev_glm, direction = "both")
summary(sev_glm_step)

pred_sev_glm <- predict(sev_glm_step, newdata = test_sev, type = "response")

RMSE5     <- rmse(test_sev$ClaimAmount, pred_sev_glm)
Gamm_Dev2 <- gamma_deviance(test_sev$ClaimAmount, pred_sev_glm)
AIC2      <- AIC(sev_glm_step)
RMSE5
Gamm_Dev2
AIC2

# Premium
# Severity predictions needed for ALL test policies (not just those with claims)
pred_sev_glm_all <- predict(sev_glm_step, newdata = test_data, type = "response")
pred_prem_glm    <- pred_freq_glm * pred_sev_glm_all

RMSE6 <- rmse(test_data$ClaimAmount, pred_prem_glm)
RMSE6

# 6. XGBoost 

# XGBoost requires fully numeric matrix input; factors converted to dummy variables

# Frequency
train_matrix_freq <- model.matrix(ClaimNb ~ VehPower + VehAge + DrivAge + BonusMalus +
                                    VehBrand + VehGas + Area + Region - 1,
                                  data = train_data)

test_matrix_freq  <- model.matrix(ClaimNb ~ VehPower + VehAge + DrivAge + BonusMalus +
                                    VehBrand + VehGas + Area + Region - 1,
                                  data = test_data)

dtrain_freq <- xgb.DMatrix(data  = train_matrix_freq, label = train_data$ClaimNb)
dtest_freq  <- xgb.DMatrix(data  = test_matrix_freq,  label = test_data$ClaimNb)

cat("Frequency training matrix dimensions:", dim(train_matrix_freq), "\n")
cat("Frequency test matrix dimensions:    ", dim(test_matrix_freq),  "\n")

# Frequency Model Training 
params_freq <- list(
  objective        = "count:poisson",  # Poisson objective for count data
  eta              = 0.1,              # learning rate
  max_depth        = 6,                # maximum tree depth
  min_child_weight = 10,               # minimum observations in a leaf node
  subsample        = 0.8,              # fraction of training observations per tree
  colsample_bytree = 0.8               # fraction of features per tree
)

set.seed(42)
xgb_freq <- xgb.train(
  params                = params_freq,
  data                  = dtrain_freq,
  nrounds               = 500,
  evals                 = list(train = dtrain_freq, test = dtest_freq),
  verbose               = 1,
  print_every_n         = 20,
  early_stopping_rounds = 20           # stop if no test improvement for 20 rounds
)

pred_freq_xgb <- predict(xgb_freq, dtest_freq)

RMSE7     <- rmse(test_data$ClaimNb, pred_freq_xgb)
Poss_Dev3 <- poisson_deviance(test_data$ClaimNb, pred_freq_xgb)
RMSE7
Poss_Dev3

# Severity
train_matrix_sev <- model.matrix(ClaimAmount ~ VehPower + VehAge + DrivAge + BonusMalus +
                                   VehBrand + VehGas + Area + Density - 1,
                                 data = train_sev)

test_matrix_sev  <- model.matrix(ClaimAmount ~ VehPower + VehAge + DrivAge + BonusMalus +
                                   VehBrand + VehGas + Area + Density - 1,
                                 data = test_sev)

dtrain_sev <- xgb.DMatrix(data  = train_matrix_sev, label = train_sev$ClaimAmount)
dtest_sev  <- xgb.DMatrix(data  = test_matrix_sev,  label = test_sev$ClaimAmount)

cat("Severity training matrix dimensions:", dim(train_matrix_sev), "\n")
cat("Severity test matrix dimensions:    ", dim(test_matrix_sev),  "\n")

# Severity Model Training
params_sev <- list(
  objective        = "reg:gamma",  # Gamma objective for claim amounts
  eta              = 0.05,         # slower learning rate than frequency model
  max_depth        = 4,            # shallower trees to reduce overfitting
  min_child_weight = 20,           # more observations required per leaf
  subsample        = 0.7,
  colsample_bytree = 0.7,
  gamma            = 1             
)

set.seed(42)
xgb_sev <- xgb.train(
  params                = params_sev,
  data                  = dtrain_sev,
  nrounds               = 500,
  evals                 = list(train = dtrain_sev, test = dtest_sev),
  verbose               = 1,
  print_every_n         = 20,
  early_stopping_rounds = 30       # stop if no test improvement for 30 rounds
)

pred_sev_xgb <- predict(xgb_sev, dtest_sev)

RMSE8     <- rmse(test_sev$ClaimAmount, pred_sev_xgb)
Gamm_Dev3 <- gamma_deviance(test_sev$ClaimAmount, pred_sev_xgb)
RMSE8
Gamm_Dev3

# Premium
test_matrix_all  <- model.matrix(ClaimAmount ~ VehPower + VehAge + DrivAge + BonusMalus +
                                   VehBrand + VehGas + Area + Density - 1,
                                 data = test_data)

dtest_all        <- xgb.DMatrix(data = test_matrix_all)
pred_sev_xgb_all <- predict(xgb_sev, dtest_all)

# Pure premium = predicted frequency x predicted severity
pred_prem_xgb <- pred_freq_xgb * pred_sev_xgb_all

RMSE9 <- rmse(test_data$ClaimAmount, pred_prem_xgb)
RMSE9