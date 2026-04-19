# Install needed packages
install.packages(c("baseballr", "dplyr", "lubridate", "zoo", "xgboost"))

# Import needed libraries
library(baseballr)
library(dplyr)
library(lubridate)
library(zoo)
library(xgboost)

# Load in data
# seasons 2025 and 2026 so far used
games_2025 <- mlb_schedule(season = 2025)
games_2026 <- mlb_schedule(season = 2026)

# Combine these into one dataset
games <- bind_rows(games_2025, games_2026)

# Clean the data and standardise it
games <- games %>%
  rename(
    home_score = teams_home_score,
    away_score = teams_away_score,
    home_team = teams_home_team_name,
    away_team = teams_away_team_name
  ) %>%
  filter(!is.na(home_score), !is.na(away_score)) %>%
  mutate(
    game_date = as.Date(game_date),
    home_win = ifelse(home_score > away_score, 1, 0)
  ) %>%
  arrange(game_date)



# Home team rolling win %
games <- games %>%
  group_by(home_team) %>%
  mutate(home_win_pct = lag(cummean(home_win))) %>%
  ungroup()

# Away team rolling win %
games <- games %>%
  group_by(away_team) %>%
  mutate(away_win_pct = lag(cummean(1 - home_win))) %>%
  ungroup()

# Rolling runs (last 10 games)

# For the home team
games <- games %>%
  group_by(home_team) %>%
  mutate(home_runs_avg = rollmean(lag(home_score), 10, fill = NA)) %>%
  ungroup()

# For the away team
games <- games %>%
  group_by(away_team) %>%
  mutate(away_runs_avg = rollmean(lag(away_score), 10, fill = NA)) %>%
  ungroup()

# Prepare the data model
model_data <- games %>%
  select(home_win, home_win_pct, away_win_pct,
         home_runs_avg, away_runs_avg) %>%
  na.omit()


# Use xgboost to train the data model
X <- as.matrix(model_data %>% select(-home_win))
y <- model_data$home_win
dtrain <- xgb.DMatrix(data = X, label = y)
model <- xgboost::xgb.train(
  params = list(
    objective = "binary:logistic",
    eval_metric = "logloss"
  ),
  data = dtrain,
  nrounds = 200,
  verbose = 0
)

# Prepare the games that will occour today and tommorow
today_games <- mlb_schedule(season = 2026) %>%
  rename(
    home_team = teams_home_team_name,
    away_team = teams_away_team_name
  ) %>%
  filter(as.Date(game_date) >= Sys.Date(),
         as.Date(game_date) <= Sys.Date() + 1)



# Get latest stats per team
latest_stats <- games %>%
  group_by(home_team) %>%
  summarise(
    home_win_pct = last(home_win_pct),
    home_runs_avg = last(home_runs_avg)
  )

latest_away <- games %>%
  group_by(away_team) %>%
  summarise(
    away_win_pct = last(away_win_pct),
    away_runs_avg = last(away_runs_avg)
  )

# Merge into today's games
today_games <- today_games %>%
  left_join(latest_stats, by = "home_team") %>%
  left_join(latest_away, by = "away_team")


# Make the predictions
X_today <- as.matrix(today_games %>%
                       select(home_win_pct, away_win_pct,
                              home_runs_avg, away_runs_avg))

today_games$home_win_prob <- predict(model, X_today)

# Outputting results
results <- today_games %>%
  select(home_team, away_team, home_win_prob)

# Find todays games
today_games <- today_games %>%
  mutate(
    game_datetime = ymd_hms(game_date, tz = "UTC"),
    game_time = format(with_tz(game_datetime, "Europe/London"), "%H:%M")
  )


# Estimate the result probabilites
results <- today_games %>%
  mutate(
    matchup = paste(away_team, "vs", home_team)
  ) %>%
  arrange(game_datetime) %>%
  select(
    game_time,
    matchup,
    venue_name,
    home_win_prob
  )


# Print all of the games for Today and Tomorrow
print(results, n = Inf)
