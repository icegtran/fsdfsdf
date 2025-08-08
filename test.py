import time
import json
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split, GridSearchCV
from nba_api.stats.static import players
from nba_api.stats.endpoints import playergamelog

def fetch_player_gamelog(player_id, season='2023', delay=1):
    try:
        gamelog = playergamelog.PlayerGameLog(player_id=player_id, season=season)
        df = gamelog.get_data_frames()[0]
        time.sleep(delay)  # Wait for 'delay' seconds before making the next call
        return df
    except Exception as e:
        print(f"Error fetching data for player ID {player_id}: {e}")
        return pd.DataFrame()

def prepare_features(df):
    # Enhanced Feature Engineering
    df['FG%'] = df['FGM'] / df['FGA'].replace(0, 1)  # Field Goal Percentage
    df['3P%'] = df['FG3M'] / df['FG3A'].replace(0, 1)  # Three-Point Percentage
    df['FT%'] = df['FTM'] / df['FTA'].replace(0, 1)  # Free Throw Percentage
    df['EFF'] = (df['PTS'] + df['REB'] + df['AST'] + df['STL'] + df['BLK']) - ((df['FGA'] - df['FGM']) + (df['FTA'] - df['FTM']) + df['TO'])  # Efficiency
    features = df[['MIN', 'FGA', 'FG3A', 'FTA', 'FG%', '3P%', 'FT%', 'EFF']]  # Updated feature set
    return features

def train_xgboost_model(X, y):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    # Model Tuning
    xgb_model = xgb.XGBRegressor(objective='reg:squarederror')
    parameters = {
        'colsample_bytree': [0.3, 0.7],
        'learning_rate': [0.01, 0.1],
        'max_depth': [5, 7],
        'alpha': [5, 10],
        'n_estimators': [100, 200]
    }
    clf = GridSearchCV(xgb_model, parameters, cv=3, scoring='neg_mean_squared_error')
    clf.fit(X_train, y_train)
    best_model = clf.best_estimator_
    print(f"Best parameters found: {clf.best_params_}")
    return best_model

def fetch_and_train_models(active_players, season='2023'):
    all_player_data = []
    for player in active_players:
        player_id = player['id']
        player_name = player['full_name']
        print(f"Fetching data for {player_name}...")
        df = fetch_player_gamelog(player_id, season)
        if not df.empty:
            all_player_data.append(df)
            time.sleep(1)  # To respect API rate limits

    full_dataset = pd.concat(all_player_data)
    features = prepare_features(full_dataset)
    
    # Define your targets
    assists = full_dataset['AST']
    threes_made = full_dataset['FG3M']
    rebounds = full_dataset['REB']

    # Train models
    assists_model = train_xgboost_model(features, assists)
    threes_model = train_xgboost_model(features, threes_made)
    rebounds_model = train_xgboost_model(features, rebounds)

    return {'assists': assists_model, 'threes': threes_model, 'rebounds': rebounds_model}

def predict_stats(models, player_id, season='2023'):
    player_games = fetch_player_gamelog(player_id, season)
    if player_games.empty:
        return None

    features = prepare_features(player_games)
    predictions = {
        'assists': models['assists'].predict(features.iloc[-1:].to_numpy())[0],
        'threes': models['threes'].predict(features.iloc[-1:].to_numpy())[0],
        'rebounds': models['rebounds'].predict(features.iloc[-1:].to_numpy())[0]
    }
    return predictions

def write_predictions_to_jsonl(active_players, models):
    with open('nba_predictions.jsonl', 'w') as file:
        for player in active_players:
            player_id = player['id']
            player_name = player['full_name']
            predictions = predict_stats(models, player_id)
            if predictions:
                system_message = {"role": "system", "content": "You are a knowledgeable NBA assistant with predictive capabilities."}
                user_message = {"role": "user", "content": f"What are the predicted stats for {player_name} in the next game?"}
                assistant_message = {"role": "assistant", "content": f"In the next game, {player_name} is predicted to have {predictions['assists']:.2f} assists, {predictions['threes']:.2f} three-pointers made, and {predictions['rebounds']:.2f} rebounds."}

                json_object = json.dumps({"messages": [system_message, user_message, assistant_message]})
                file.write(json_object + '\n')

# Main execution
active_players_list = players.get_active_players()
models = fetch_and_train_models(active_players_list, '2023')
write_predictions_to_jsonl(active_players_list, models)
