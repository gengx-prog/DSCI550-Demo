"""Download one complete current v6.0 live cross-section into a round-named file."""
from pathlib import Path
from tempfile import TemporaryDirectory
import pyarrow.parquet as pq
from numerapi import NumerAPI

def main():
    root=Path(__file__).resolve().parents[1]
    folder=root/"downloads";folder.mkdir(exist_ok=True)
    api=NumerAPI()
    number=api.get_current_round()
    filename=folder/f"round_{number}.parquet"
    if filename.exists(): raise FileExistsError(filename)
    with TemporaryDirectory(dir=folder) as scratch:
        temp=Path(scratch)/"live.parquet"
        api.download_dataset("v6.0/live.parquet",str(temp),round_num=number)
        info=pq.read_table(temp,columns=["date","numerai_ticker"]).to_pandas()
        if info.empty or info.date.nunique()!=1 or info.isna().any().any() or info.numerai_ticker.duplicated().any():
            raise ValueError("Invalid live cross-section")
        if number!=api.get_current_round():raise RuntimeError("Round changed during download; run again")
        temp.rename(filename)
    print("Round",number,"date",info.date.iloc[0],"rows",len(info),"file",filename)
if __name__=="__main__":main()
