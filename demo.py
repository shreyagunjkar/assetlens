import os
from pathlib import Path
import requests,streamlit as st
st.set_page_config(page_title='AssetLens · 3D asset search',page_icon='🔎',layout='wide')
st.markdown('''<style>.block-container{max-width:1300px;padding-top:2rem}h1{letter-spacing:-2px}.stCaption{line-height:1.5}</style>''',unsafe_allow_html=True)
@st.cache_resource
def local_engine():
    from artifact_bootstrap import ensure_artifacts
    ensure_artifacts()
    import api
    return api
BASE=os.environ.get('API_URL','')
st.caption('MULTIMODAL RETRIEVAL · PUBLIC 3D ASSETS')
st.title('Find the asset you have in mind.')
st.write('Describe an object or upload a reference image to search 6,599 public 3D assets.')
with st.expander('How search works and dataset limitations'):
    st.write('CLIP compares your query with rendered thumbnails. Scores measure similarity, not probability. The evaluation uses public LVIS category labels and independent software-rendered views; it does not establish geometric or physical equivalence. All results retain source and creator attribution.')
mode=st.segmented_control('Search with',['Text','Image'],default='Text')
with st.form('search'):
    text=st.text_input('Describe the object',placeholder='a wooden chair with a curved back') if mode=='Text' else ''
    upload=st.file_uploader('Reference image',type=['png','jpg','jpeg']) if mode=='Image' else None
    submitted=st.form_submit_button('Search assets',type='primary')
if submitted:
    try:
        with st.spinner('Searching the library…'):
            if BASE:
                if mode=='Text':
                    if not text.strip(): st.warning('Enter a description.'); st.stop()
                    r=requests.post(BASE+'/search/text',json={'text':text,'k':10},timeout=120)
                else:
                    if upload is None: st.warning('Choose an image.'); st.stop()
                    r=requests.post(BASE+'/search/image',files={'file':(upload.name,upload.getvalue(),upload.type)},timeout=120)
                r.raise_for_status(); data=r.json()
            else:
                engine=local_engine()
                if mode=='Text':
                    if not text.strip(): st.warning('Enter a description.'); st.stop()
                    data=engine.text(engine.Query(text=text,k=10))
                else:
                    if upload is None: st.warning('Choose an image.'); st.stop()
                    import io
                    from starlette.datastructures import UploadFile
                    data=engine.image(UploadFile(file=io.BytesIO(upload.getvalue()),filename=upload.name))
        st.caption(f"Top matches · {data['server_ms']:.0f} ms server processing")
        cols=st.columns(5)
        for i,item in enumerate(data['results']):
            with cols[i%5]:
                with st.container(border=True):
                    picture=requests.get(BASE+item['thumbnail'],timeout=30).content if BASE else str(Path('data/images')/Path(item['thumbnail']).name)
                    st.image(picture,width='stretch')
                    st.markdown(f"**{i+1}. {item['name'][:50]}**")
                    st.caption(f"{item['category'].replace('_',' ')} · similarity {item['score']:.3f}")
                    st.link_button('View source asset',item['source'])
                    st.caption(f"{item['creator']} · {item['license']}")
    except Exception as exc: st.error(f'Search unavailable: {exc}')
st.divider(); st.caption('AssetLens · PyTorch / OpenCLIP / FAISS / MLflow · Source attribution accompanies each result.')
