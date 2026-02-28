import pandas as pd
import numpy as np
import os
import requests
import pickle
from datetime import datetime
from sklearn.preprocessing import LabelEncoder, StandardScaler

class NRLDataLoader:
    CURRENT_TEAMS = [
        "Brisbane Broncos", "Canberra Raiders", "Canterbury-Bankstown Bulldogs",
        "Cronulla-Sutherland Sharks", "Dolphins", "Gold Coast Titans",
        "Manly-Warringah Sea Eagles", "Melbourne Storm", "Newcastle Knights",
        "New Zealand Warriors", "North Queensland Cowboys", "Parramatta Eels",
        "Penrith Panthers", "South Sydney Rabbitohs", "St George Illawarra Dragons",
        "Sydney Roosters", "Wests Tigers"
    ]
    
    # Team to Home City Mapping
    TEAM_CITY_MAP = {
        "Brisbane Broncos": "Brisbane", "Canberra Raiders": "Canberra", "Canterbury-Bankstown Bulldogs": "Sydney",
        "Cronulla-Sutherland Sharks": "Sydney", "Dolphins": "Brisbane", "Gold Coast Titans": "Gold Coast",
        "Manly-Warringah Sea Eagles": "Sydney", "Melbourne Storm": "Melbourne", "Newcastle Knights": "Newcastle",
        "New Zealand Warriors": "Auckland", "North Queensland Cowboys": "Townsville", "Parramatta Eels": "Sydney",
        "Penrith Panthers": "Sydney", "South Sydney Rabbitohs": "Sydney", "St George Illawarra Dragons": "Sydney",
        "Sydney Roosters": "Sydney", "Wests Tigers": "Sydney"
    }

    # Venue to City Mapping (Covers major venues from dataset)
    VENUE_CITY_MAP = {
        "Accor Stadium": "Sydney", "Allianz Stadium": "Sydney", "CommBank Stadium": "Sydney", 
        "Jubilee Stadium": "Sydney", "Leichhardt Oval": "Sydney", "Campbelltown Stadium": "Sydney",
        "BlueBet Stadium": "Sydney", "4 Pines Park (Brookvale Oval)": "Sydney", "Sharks Stadium": "Sydney",
        "Belmore Sports Ground": "Sydney", "SCG": "Sydney", "Suncorp Stadium": "Brisbane",
        "Kayo Stadium": "Brisbane", "Moreton Daily Stadium": "Brisbane", "Cbus Super Stadium": "Gold Coast",
        "McDonald Jones Stadium": "Newcastle", "GIO Stadium": "Canberra", "AAMI Park": "Melbourne",
        "Go Media Stadium": "Auckland", "Apollo Projects Stadium": "Auckland", "Sky Stadium": "Auckland",
        "QCB Stadium": "Townsville", "WIN Stadium": "Wollongong", "Central Coast Stadium": "Gosford"
    }

    # City to State/Region (for distance approximation)
    CITY_REGION = {
        "Sydney": "NSW", "Wollongong": "NSW", "Newcastle": "NSW", "Canberra": "ACT",
        "Brisbane": "QLD", "Gold Coast": "QLD", "Townsville": "QLD", "Melbourne": "VIC",
        "Auckland": "NZ", "Gosford": "NSW"
    }

    def __init__(self, file_path="nrl.xlsx"):
        self.file_path = file_path
        self.le_team = LabelEncoder()
        self.scaler = StandardScaler()
        self.df = None
        self.feature_cols = ['Home_ID', 'Away_ID', 'Home_Avg_Scored', 'Home_Avg_Conceded', 
                            'Away_Avg_Scored', 'Away_Avg_Conceded', 'H2H_Home_Win_Rate',
                            'Home_Odds', 'Away_Odds', 'Home_Travel', 'Away_Travel']

    def get_current_teams(self):
        """Returns the list of active NRL teams."""
        return self.CURRENT_TEAMS

    def get_travel_score(self, team, venue):
        """Calculates a numerical travel fatigue score (0-3)."""
        home_city = self.TEAM_CITY_MAP.get(team, "Unknown")
        venue_city = self.VENUE_CITY_MAP.get(venue, "Unknown")
        
        if home_city == venue_city: return 0 # Home game
        
        h_region = self.CITY_REGION.get(home_city, "Other")
        v_region = self.CITY_REGION.get(venue_city, "Other")
        
        if h_region == v_region: return 1 # Short travel (same state)
        if h_region == "NZ" or v_region == "NZ": return 3 # International / Heavy travel
        if h_region == "QLD" and venue_city == "Townsville": return 2 # QLD to Townsville is long
        
        return 2 # Standard interstate travel

    def sync_data(self, url):
        """Checks if remote data is newer and downloads if necessary. Returns True if data was updated."""
        print(f"Checking for updates from {url}...")
        try:
            response = requests.head(url)
            remote_last_modified = response.headers.get('Last-Modified')
            
            if remote_last_modified:
                remote_time = datetime.strptime(remote_last_modified, '%a, %d %b %Y %H:%M:%S %Z')
                
                if os.path.exists(self.file_path):
                    local_time = datetime.fromtimestamp(os.path.getmtime(self.file_path))
                    if remote_time <= local_time:
                        print("Local data is up to date.")
                        return False
            
            print("New data available. Downloading...")
            r = requests.get(url)
            with open(self.file_path, 'wb') as f:
                f.write(r.content)
            print("Download complete.")
            return True
        except Exception as e:
            print(f"Warning: Could not sync data: {e}. Using local copy if available.")
            return False

    def load_data(self):
        """Loads and cleans the NRL historical data."""
        if not os.path.exists(self.file_path):
            raise FileNotFoundError(f"Data file not found: {self.file_path}")

        try:
            self.df = pd.read_excel(self.file_path, sheet_name='Data', header=1)
            required_cols = ['Home Team', 'Away Team', 'Home Score', 'Away Score', 'Date']
            for col in required_cols:
                if col not in self.df.columns:
                    raise ValueError(f"Missing required column: {col}")

            self.df = self.df.dropna(subset=required_cols)
            
            # Standardize team names
            self.df['Home Team'] = self.df['Home Team'].replace({'St. George Illawarra Dragons': 'St George Illawarra Dragons'})
            self.df['Away Team'] = self.df['Away Team'].replace({'St. George Illawarra Dragons': 'St George Illawarra Dragons'})
            
            # Filter for current teams
            self.df = self.df[self.df['Home Team'].isin(self.CURRENT_TEAMS) & 
                             self.df['Away Team'].isin(self.CURRENT_TEAMS)]
            
            self.df['Date'] = pd.to_datetime(self.df['Date'])
            self.df = self.df.sort_values('Date')
            print(f"Loaded {len(self.df)} games involving current teams.")
            return self.df
        except Exception as e:
            print(f"Error loading Excel file: {e}")
            raise

    def engineer_features(self, alpha=0.3):
        """Calculates advanced form features using EWMA and Head-to-Head history."""
        if self.df is None:
            self.load_data()

        print(f"Engineering features with EWMA (alpha={alpha})...")
        team_history = {} # team -> {'scored': last_ewma_s, 'conceded': last_ewma_c}
        h2h_history = {}  # (teamA, teamB) -> [results]
        feature_list = []

        # Sort by date just in case
        self.df = self.df.sort_values('Date')

        for idx, row in self.df.iterrows():
            h_team = row['Home Team']
            a_team = row['Away Team']
            
            # 1. Get current EWMA stats for both teams
            def get_stats(team):
                if team not in team_history:
                    return 0.0, 0.0
                return team_history[team]['scored'], team_history[team]['conceded']

            h_ewma_s, h_ewma_c = get_stats(h_team)
            a_ewma_s, a_ewma_c = get_stats(a_team)

            # 2. Get Head-to-Head win rate
            matchup = tuple(sorted([h_team, a_team]))
            if matchup not in h2h_history:
                h2h_history[matchup] = []
            
            recent_h2h = h2h_history[matchup]
            if not recent_h2h:
                h2h_win_rate = 0.5 # Neutral
            else:
                # Calculate win rate for the home team in this matchup
                h_wins = 0
                for h2h_h, h2h_a, h2h_res in recent_h2h:
                    if h2h_res == 0: # Home win
                        if h2h_h == h_team: h_wins += 1
                    elif h2h_res == 1: # Away win
                        if h2h_a == h_team: h_wins += 1
                h2h_win_rate = h_wins / len(recent_h2h)

            feature_list.append({
                'Home_Avg_Scored': h_ewma_s,
                'Home_Avg_Conceded': h_ewma_c,
                'Away_Avg_Scored': a_ewma_s,
                'Away_Avg_Conceded': a_ewma_c,
                'H2H_Home_Win_Rate': h2h_win_rate,
                'Home_Odds': float(row['Home Odds']) if pd.notnull(row['Home Odds']) else 2.0,
                'Away_Odds': float(row['Away Odds']) if pd.notnull(row['Away Odds']) else 2.0,
                'Home_Travel': float(self.get_travel_score(h_team, row['Venue'])),
                'Away_Travel': float(self.get_travel_score(a_team, row['Venue']))
            })

            # 3. Update team history with EWMA
            def update_team(team, scored, conceded):
                if team not in team_history:
                    team_history[team] = {'scored': float(scored), 'conceded': float(conceded)}
                else:
                    team_history[team]['scored'] = alpha * scored + (1 - alpha) * team_history[team]['scored']
                    team_history[team]['conceded'] = alpha * conceded + (1 - alpha) * team_history[team]['conceded']

            update_team(h_team, row['Home Score'], row['Away Score'])
            update_team(a_team, row['Away Score'], row['Home Score'])

            # 4. Update H2H history
            res = 0 if row['Home Score'] > row['Away Score'] else (1 if row['Away Score'] > row['Home Score'] else 2)
            h2h_history[matchup].append((h_team, a_team, res))

        f_df = pd.DataFrame(feature_list, index=self.df.index)
        self.df = pd.concat([self.df, f_df], axis=1)

        # Update feature columns to include Travel
        self.feature_cols = ['Home_ID', 'Away_ID', 'Home_Avg_Scored', 'Home_Avg_Conceded', 
                            'Away_Avg_Scored', 'Away_Avg_Conceded', 'H2H_Home_Win_Rate',
                            'Home_Odds', 'Away_Odds', 'Home_Travel', 'Away_Travel']

        all_teams = pd.concat([self.df['Home Team'], self.df['Away Team']]).unique()
        self.le_team.fit(all_teams)
        self.df['Home_ID'] = self.le_team.transform(self.df['Home Team'])
        self.df['Away_ID'] = self.le_team.transform(self.df['Away Team'])

        def get_result(row):
            if row['Home Score'] > row['Away Score']: return 0
            if row['Away Score'] > row['Home Score']: return 1
            return 2
        self.df['Target'] = self.df.apply(get_result, axis=1)
        self.df['Total_Score'] = self.df['Home Score'] + self.df['Away Score']
        return self.df

    def get_train_test_split(self, train_size=0.8):
        X = self.df[self.feature_cols].values
        y_class = self.df['Target'].values
        y_reg = self.df['Total_Score'].values
        
        split_idx = int(len(X) * train_size)
        X_train, X_test = X[:split_idx], X[split_idx:]
        y_c_train, y_c_test = y_class[:split_idx], y_class[split_idx:]
        y_r_train, y_r_test = y_reg[:split_idx], y_reg[split_idx:]
        
        X_train[:, 2:] = self.scaler.fit_transform(X_train[:, 2:])
        X_test[:, 2:] = self.scaler.transform(X_test[:, 2:])
        
        return X_train, X_test, (y_c_train, y_r_train), (y_c_test, y_r_test)

    def save_preprocessors(self, path="preprocessors.pkl"):
        """Saves encoders and scalers to disk."""
        with open(path, 'wb') as f:
            pickle.dump({'le_team': self.le_team, 'scaler': self.scaler}, f)
        print(f"Preprocessors saved to {path}")

    def load_preprocessors(self, path="preprocessors.pkl"):
        """Loads encoders and scalers from disk."""
        if os.path.exists(path):
            with open(path, 'rb') as f:
                data = pickle.load(f)
                self.le_team = data['le_team']
                self.scaler = data['scaler']
            print(f"Preprocessors loaded from {path}")
            return True
        return False

    def get_prediction_features(self, home_team, away_team, home_odds=2.0, away_odds=2.0, venue=None):
        """Prepares a feature vector for a specific matchup using latest stats and travel intel."""
        if self.df is None:
            self.load_data()
            self.engineer_features()

        def get_team_stats(team):
            team_games = self.df[(self.df['Home Team'] == team) | (self.df['Away Team'] == team)]
            if team_games.empty: 
                return 0.0, 0.0
            last_game = team_games.iloc[-1]
            if last_game['Home Team'] == team:
                return last_game['Home_Avg_Scored'], last_game['Home_Avg_Conceded']
            else:
                return last_game['Away_Avg_Scored'], last_game['Away_Avg_Conceded']

        h_idx = self.le_team.transform([home_team])[0]
        a_idx = self.le_team.transform([away_team])[0]
        h_s, h_c = get_team_stats(home_team)
        a_s, a_c = get_team_stats(away_team)

        # Calculate H2H Win Rate
        matchup = tuple(sorted([home_team, away_team]))
        h2h_games = self.df[((self.df['Home Team'] == home_team) & (self.df['Away Team'] == away_team)) |
                            ((self.df['Home Team'] == away_team) & (self.df['Away Team'] == home_team))]
        
        if h2h_games.empty:
            h2h_rate = 0.5
        else:
            h_wins = 0
            for _, g in h2h_games.iterrows():
                if g['Home Score'] > g['Away Score']:
                    if g['Home Team'] == home_team: h_wins += 1
                elif g['Away Score'] > g['Home Score']:
                    if g['Away Team'] == home_team: h_wins += 1
            h2h_rate = h_wins / len(h2h_games)

        # Default venue to home ground if not provided
        if not venue:
            # Find the most recent home venue for this team
            h_games = self.df[self.df['Home Team'] == home_team]
            venue = h_games.iloc[-1]['Venue'] if not h_games.empty else "Suncorp Stadium"

        h_travel = float(self.get_travel_score(home_team, venue))
        a_travel = float(self.get_travel_score(away_team, venue))

        raw_features = np.array([[h_idx, a_idx, h_s, h_c, a_s, a_c, h2h_rate, float(home_odds), float(away_odds), h_travel, a_travel]])
        scaled_features = raw_features.copy()
        # Scale only the numeric stats (indices 2 to 6)
        scaled_features[:, 2:] = self.scaler.transform(scaled_features[:, 2:])
        
        # Return both for model (scaled) and UI (raw)
        return raw_features, scaled_features
