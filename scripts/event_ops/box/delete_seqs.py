"""Delete named claudeo_bisio_ sequences from the event Mosaico (key from MOSAICO_API_KEY)."""
import os, sys
from mosaicolabs import MosaicoClient
c = MosaicoClient.connect(host=os.environ["MOSAICO_HOST"], port=6726, api_key=os.environ["MOSAICO_API_KEY"])
for n in sys.argv[1:]:
    assert n.startswith("claudeo_bisio_"), n
    try:
        c.sequence_delete(n); print("deleted", n)
    except Exception as e:
        print("FAILED", n, e); sys.exit(1)
c.close()
