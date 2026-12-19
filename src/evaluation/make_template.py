"""Create a blank prediction CSV template for model evaluation."""
from pathlib import Path
import pandas as pd
p = Path("data/processed/predictions_template.csv")
p.parent.mkdir(parents=True, exist_ok=True)
pd.DataFrame(columns=["model","reference","prediction","inference_time_ms",
                      "command_reference","command_prediction"]).to_csv(p,index=False)
print(f"Created {p}")
