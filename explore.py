"""Read the supplied research dataset. Print data-quality summaries, not ads."""
import json
from pathlib import Path
import pandas as pd
from jobshield_engine import FIELDS

def main():
    root=Path(__file__).resolve().parent
    data=pd.read_csv(root/'data'/'fake_job_postings.csv',usecols=[*FIELDS,'fraudulent'])
    summary={'source_count':len(data),'class_counts':data.fraudulent.value_counts().sort_index().to_dict(),
             'missing_by_model_field':data[list(FIELDS)].isna().sum().to_dict(),
             'median_description_characters_by_label':
                 data.assign(length=data.description.fillna('').str.len()).groupby('fraudulent').length.median().to_dict()}
    print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
