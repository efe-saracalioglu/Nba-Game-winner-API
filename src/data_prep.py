import pandas as pd
import numpy as np

def calculate_elo(df, k_factor=20):
    """
    Her maç sonrası takımların Elo puanını günceller.
    Başlangıç puanı: 1500
    Ev sahibi avantajı: +100 puan eklenerek hesaplanır.
    """
    elo_dict = {}
    home_elos = []
    away_elos = []
    
    df = df.sort_values('GAME_DATE_EST').reset_index(drop=True)
    
    for index, row in df.iterrows():
        home_team = row['HOME_TEAM_ID']
        away_team = row['VISITOR_TEAM_ID']
        home_win = row['HOME_TEAM_WINS']
        
        r_home = elo_dict.get(home_team, 1500)
        r_away = elo_dict.get(away_team, 1500)
        
        home_elos.append(r_home)
        away_elos.append(r_away)
        
        # Beklenen Kazanma İhtimali (Ev sahibi avantajı +100)
        dr = (r_away - (r_home + 100))
        e_home = 1 / (1 + 10 ** (dr / 400))
        e_away = 1 - e_home
        
        s_home = 1 if home_win == 1 else 0
        s_away = 1 - s_home
        
        elo_dict[home_team] = r_home + k_factor * (s_home - e_home)
        elo_dict[away_team] = r_away + k_factor * (s_away - e_away)
        
    df['home_elo'] = home_elos
    df['away_elo'] = away_elos
    return df

def calculate_rest_days(df):
    """
    Takımların bir önceki maçından bu yana kaç gün geçtiğini hesaplar.
    """
    home = df[['GAME_DATE_EST', 'HOME_TEAM_ID']].rename(columns={'HOME_TEAM_ID': 'TEAM_ID'})
    away = df[['GAME_DATE_EST', 'VISITOR_TEAM_ID']].rename(columns={'VISITOR_TEAM_ID': 'TEAM_ID'})
    all_games = pd.concat([home, away]).sort_values(['TEAM_ID', 'GAME_DATE_EST'])
    
    all_games['prev_date'] = all_games.groupby('TEAM_ID')['GAME_DATE_EST'].shift(1)
    all_games['rest_days'] = (all_games['GAME_DATE_EST'] - all_games['prev_date']).dt.days
    
    all_games['rest_days'] = all_games['rest_days'].fillna(3).clip(upper=7)
    
    all_games['lookup_key'] = list(zip(all_games['GAME_DATE_EST'], all_games['TEAM_ID']))
    rest_map = pd.Series(all_games.rest_days.values, index=all_games.lookup_key).to_dict()
    
    return rest_map

def calculate_rolling_stats(df, window=10):
    """
    Son N maçtaki sayı ortalaması ve kazanma yüzdesi.
    """
    home = df[['GAME_DATE_EST', 'HOME_TEAM_ID', 'PTS_home', 'HOME_TEAM_WINS']].rename(
        columns={'HOME_TEAM_ID': 'TEAM_ID', 'PTS_home': 'PTS', 'HOME_TEAM_WINS': 'WIN'})
    away = df[['GAME_DATE_EST', 'VISITOR_TEAM_ID', 'PTS_away', 'HOME_TEAM_WINS']].rename(
        columns={'VISITOR_TEAM_ID': 'TEAM_ID', 'PTS_away': 'PTS'})
    away['WIN'] = 1 - away['HOME_TEAM_WINS'] # Deplasman kazandıysa WIN=1
    
    all_stats = pd.concat([home, away]).sort_values(['TEAM_ID', 'GAME_DATE_EST'])
    
    all_stats['last_pts_avg'] = all_stats.groupby('TEAM_ID')['PTS'].transform(lambda x: x.shift(1).rolling(window, min_periods=1).mean())
    all_stats['last_win_pct'] = all_stats.groupby('TEAM_ID')['WIN'].transform(lambda x: x.shift(1).rolling(window, min_periods=1).mean())
    
    all_stats['lookup_key'] = list(zip(all_stats['GAME_DATE_EST'], all_stats['TEAM_ID']))
    
    pts_map = pd.Series(all_stats.last_pts_avg.values, index=all_stats.lookup_key).to_dict()
    win_map = pd.Series(all_stats.last_win_pct.values, index=all_stats.lookup_key).to_dict()
    
    return pts_map, win_map

def load_and_preprocess_data(csv_path):
    df = pd.read_csv(csv_path)
    df['GAME_DATE_EST'] = pd.to_datetime(df['GAME_DATE_EST'])
    df = df.sort_values('GAME_DATE_EST')
    df = df[df['GAME_STATUS_TEXT'] == 'Final'].reset_index(drop=True)
    
    print("Elo hesaplanıyor...")
    df = calculate_elo(df)
    
    print("Rest Days hesaplanıyor...")
    rest_map = calculate_rest_days(df)
    df['home_rest'] = df.apply(lambda x: rest_map.get((x['GAME_DATE_EST'], x['HOME_TEAM_ID']), 3), axis=1)
    df['away_rest'] = df.apply(lambda x: rest_map.get((x['GAME_DATE_EST'], x['VISITOR_TEAM_ID']), 3), axis=1)
    
    print("Rolling Stats hesaplanıyor...")
    pts_map, win_map = calculate_rolling_stats(df)
    
    df['home_last_pts'] = df.apply(lambda x: pts_map.get((x['GAME_DATE_EST'], x['HOME_TEAM_ID']), 100), axis=1)
    df['home_last_win_pct'] = df.apply(lambda x: win_map.get((x['GAME_DATE_EST'], x['HOME_TEAM_ID']), 0.5), axis=1)
    
    df['away_last_pts'] = df.apply(lambda x: pts_map.get((x['GAME_DATE_EST'], x['VISITOR_TEAM_ID']), 100), axis=1)
    df['away_last_win_pct'] = df.apply(lambda x: win_map.get((x['GAME_DATE_EST'], x['VISITOR_TEAM_ID']), 0.5), axis=1)
    
    df = df.dropna()
    
    return df