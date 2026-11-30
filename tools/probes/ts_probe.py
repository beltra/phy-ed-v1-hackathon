import os
from mosaicolabs import MosaicoClient
with MosaicoClient.connect(host=os.environ["MOSAICO_HOST"], port=6726) as c:
    h = c.sequence_handler("Fun-Cats-East_pick_snowman_final_episode_000000")
    print(h.topics)
    th = h.get_topic_handler("/timeseries")
    print(th.ontology_tag, th.ontology_schema)
    st = th.get_data_streamer()
    m = next(iter(st)); print(type(m)); print(m)
    h.close()
