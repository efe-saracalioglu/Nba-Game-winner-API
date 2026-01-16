from pydantic import BaseModel

class GameStats(BaseModel):
    HOME_pts_roll_avg: float
    HOME_fg_pct_roll_avg: float
    HOME_ast_roll_avg: float
    HOME_reb_roll_avg: float
    AWAY_pts_roll_avg: float
    AWAY_fg_pct_roll_avg: float
    AWAY_ast_roll_avg: float
    AWAY_reb_roll_avg: float