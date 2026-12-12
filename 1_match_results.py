"""Cricket dataset: cleaning + answers to the 10 questions. Data file: teams_clean.csv
Run: DATA=/path/to/folder python 1_match_results.py"""
import pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt, os
D = os.environ.get('DATA', '.')          # folder containing the data files
n  = lambda s: (s - s.min()) / (s.max() - s.min())   # min-max scaling 0..1
pr = lambda s: s.rank(pct=True)                      # percentile rank 0..1

def show(num, title, res, col):
    """Print the result table and save a bar chart as q<num>.png"""
    print(f"\n=== Q{num}. {title} ===\n{res.head(20).to_string(index=False)}")
    ax = res.set_index(res.columns[0])[col if isinstance(col, list) else [col]].plot.barh(figsize=(9, 5), color=COLOR)
    ax.invert_yaxis(); ax.set_title(f"Q{num}. {title}"); plt.tight_layout(); plt.savefig(f"q{num}.png", dpi=120); plt.close()
COLOR = '#0F766E'

# ---------------- CLEANING ----------------
t = pd.read_csv(f'{D}/teams_clean.csv')
for c in ['Team', 'Vs', 'Player']: t[c] = t[c].str.strip()
t['Player'] = t.Player.str.replace(r'\s*\((c|wk|c & wk)\)|†', '', regex=True).str.strip()   # drop captain/keeper tags
t['Vs'] = t.Vs.replace({'Afganistan': 'Afghanistan', 'Netherland': 'Netherlands', 'Zimbawe': 'Zimbabwe'})
t['Date'] = pd.to_datetime(t.Date, format='%d.%m.%y')
t['Match'] = t.Date.dt.strftime('%d-%b ') + t[['Team', 'Vs']].apply(lambda r: ' v '.join(sorted(r)), axis=1)
t['SR'] = np.where(t.B > 0, t.R / t.B * 100, np.nan)       # '-' and #DIV/0! replaced by recomputed SR
pl = t.groupby(['Player', 'Team']).agg(R=('R', 'sum'), B=('B', 'sum'), **{'4s': ('4s', 'sum'), '6s': ('6s', 'sum')},
                                       Inns=('R', 'size'), WinPct=('Win', 'mean')).reset_index()
pl['SR'] = pl.R / pl.B * 100
pl['BoundaryRuns'] = 4 * pl['4s'] + 6 * pl['6s']
x = t[t.Dismissal.str.contains(r'(?:^|\s)b ')].copy()       # bowler-credited dismissals (excl. run out / retired)
x['Bowler'] = x.Dismissal.str.extract(r'(?:^|\s)b ([^()]+)$')[0].str.strip()
bw = x.groupby(['Bowler', 'Vs']).size().reset_index(name='Wkts').rename(columns={'Vs': 'Team'})

# ---------------- QUESTIONS ----------------

# Q1. Who are the top 10 batsmen based on total runs scored across all matches?
res = pl.nlargest(10, 'R')[['Player','Team','R']]
show(1, 'Top 10 batsmen by total runs', res, ['R'])

# Q2. Which 10 players have the highest strike rate among those who faced at least 50 balls?
res = pl[pl.B >= 50].nlargest(10, 'SR')[['Player','Team','B','SR']]
show(2, 'Top 10 strike rates (min 50 balls)', res, ['SR'])

# Q3. Which player scored the most fours and which scored the most sixes?
res = pl.nlargest(10, '4s')[['Player','4s','6s']]
show(3, 'Most fours and most sixes', res, ['4s', '6s'])

# Q4. Which team has won the highest number of matches, and how many?
res = (t[t.Win==1].drop_duplicates(['Match','Team'])
          .groupby('Team').size().nlargest(10).reset_index(name='Wins'))
show(4, 'Team with the most wins', res, ['Wins'])

# Q5. For each match, who was the highest scorer (player, team, opponent, date, runs)?
top = t.loc[t.groupby('Match').R.idxmax(), ['Date','Player','Team','Vs','R']].sort_values('Date')
res = top.nlargest(12, 'R')[['Player','Team','Vs','R']]
show(5, 'Top scorer in every match', res, ['R'])

# Q6. Do teams perform better chasing or batting first? Compare average runs and overall performance.
g = t.groupby(['Match','Team','Chase']).agg(total=('R','sum'), win=('Win','max')).reset_index()
res = g.groupby('Chase').agg(avg_total=('total','mean'), win_pct=('win','mean'), n=('win','size')).reset_index()
res['win_pct'] *= 100; res['Chase'] = res.Chase.map({0:'Batting first', 1:'Chasing'})
show(6, 'Chasing vs batting first', res, ['win_pct'])

# Q7. Who are the top 10 bowlers by wickets, and their average economy rates?
res = bw.nlargest(10, 'Wkts')   # wickets parsed from 'Dismissal' text (c/b/lbw/st ... b <bowler>)
show(7, 'Top 10 bowlers by wickets', res, ['Wkts'])

# Q8. Who scored the most runs through boundaries, and how does their strike rate compare?
res = pl.nlargest(10, 'BoundaryRuns')[['Player','BoundaryRuns','SR','Team']]   # 4*fours + 6*sixes
show(8, 'Boundary scorers vs the rest', res, ['BoundaryRuns'])

# Q9. Create a Player Performance Score from runs, SR, fours, sixes and balls faced; rank the top 20.
b = pl[pl.B >= 30].copy()
b['PPS'] = 100*(.35*n(b.R) + .25*n(b.SR) + .10*n(b['4s']) + .15*n(b['6s']) + .15*n(b.B))
res = b.nlargest(20, 'PPS')[['Player','Team','PPS']]
show(9, 'Player Performance Score - top 20', res, ['PPS'])

# Q10. Combine batting and bowling to find the top 10 all-rounders with a Match Impact Score.
a = pl.copy()
a['Wkts'] = a.apply(lambda r: bw[(bw.Team==r.Team) & bw.Bowler.map(lambda b: r.Player==b or r.Player.endswith(' '+b))].Wkts.sum(), axis=1)
a = a[(a.Wkts>=2) & (a.B>=20)]
a['MIS'] = 100*(.30*n(a.R)+.20*n(a.SR)+.15*n(a.BoundaryRuns)+.25*n(a.Wkts)+.10*n(a.WinPct))
res = a.nlargest(10, 'MIS')[['Player','Team','R','Wkts','MIS']]
show(10, 'Top 10 all-rounders (Match Impact Score)', res, ['MIS'])
