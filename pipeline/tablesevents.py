from tables import tables_cleaning
from  transformation import build_all_events

tables = tables_cleaning()

events = build_all_events(tables)
print(type(events))
events.to_csv("data/events.csv", index=False)