import html,io,json,os
from pathlib import Path
import requests,streamlit as st
st.set_page_config(page_title='AssetLens · Find your next 3D asset',page_icon='◇',layout='wide')
st.markdown(Path('ui.css').read_text(),unsafe_allow_html=True)
@st.cache_resource
def local_engine():
    from artifact_bootstrap import ensure_artifacts
    ensure_artifacts()
    import api
    return api
BASE=os.environ.get('API_URL','')
def example(text):
    st.session_state['query_text']=text
    st.session_state['search_mode']='Text description'
    st.session_state['pending_query']=text
def reset():
    st.session_state.pop('matches',None)
    st.session_state['query_text']=''
nav=st.columns([4,1],vertical_alignment='center')
with nav[0]:st.markdown('<div class="brand"><span class="brandmark">◇</span>AssetLens<span>The public 3D collection</span></div>',unsafe_allow_html=True)
with nav[1]:st.link_button('View project ↗','https://github.com/shreyagunjkar/assetlens',type='tertiary',width='stretch')
st.markdown('''<div class="hero"><div class="eyebrow">DISCOVER BY DESCRIPTION OR IMAGE</div><h1>Find your next<br><span>3D asset.</span></h1><p>A few words. A reference image. Explore a collection of shapes, objects, and ideas for your next scene.</p><div class="stats"><div><strong>6,599</strong>public assets</div><div><strong>1,069</strong>categories</div><div><strong>2 ways</strong>to find a match</div></div></div>''',unsafe_allow_html=True)
with st.container(key='search_panel'):
    mode=st.segmented_control('Search mode',['Text description','Reference image'],default='Text description',key='search_mode',label_visibility='collapsed')
    with st.form('search_form',border=False):
        if mode=='Text description':
            left,right=st.columns([5,1.25],vertical_alignment='bottom')
            with left:text=st.text_input('Describe the asset',placeholder='Try “a wooden chair with a curved back”',key='query_text',label_visibility='collapsed')
            with right:submitted=st.form_submit_button('Find assets',type='primary',key='search_submit',width='stretch')
            upload=None
        else:
            upload=st.file_uploader('Drop in a reference image',type=['png','jpg','jpeg'],key='reference_image',help='Use an image with one clear object. PNG or JPG, up to 10 MB.')
            text='';submitted=st.form_submit_button('Find similar assets',type='primary',key='image_submit',width='stretch')
    st.caption('Search by shape, color, style, or a familiar object. Try one clear idea at a time.')
with st.container(key='examples'):
    cols=st.columns([.45,1,1,1,1],vertical_alignment='center')
    with cols[0]:st.caption('TRY IT')
    for col,label,query in zip(cols[1:],['Wooden chair','Vintage lamp','Sports car','Ceramic vase'],['a wooden chair','a vintage table lamp','a blue sports car','a ceramic vase']):
        with col:st.button(label,key='example_'+label,on_click=example,args=(query,),width='stretch')
pending=st.session_state.pop('pending_query',None)
if submitted or pending:
    try:
        with st.spinner('Finding your matches…'):
            if BASE:
                if mode=='Text description':
                    if not text.strip():st.warning('Describe the object you want to find.');st.stop()
                    r=requests.post(BASE+'/search/text',json={'text':text,'k':10},timeout=120)
                else:
                    if upload is None:st.warning('Choose a reference image first.');st.stop()
                    r=requests.post(BASE+'/search/image',files={'file':(upload.name,upload.getvalue(),upload.type)},timeout=120)
                r.raise_for_status();data=r.json()
            else:
                engine=local_engine()
                if mode=='Text description':
                    if not text.strip():st.warning('Describe the object you want to find.');st.stop()
                    data=engine.text(engine.Query(text=text,k=10))
                else:
                    if upload is None:st.warning('Choose a reference image first.');st.stop()
                    from starlette.datastructures import UploadFile
                    data=engine.image(UploadFile(file=io.BytesIO(upload.getvalue()),filename=upload.name))
        st.session_state['matches']=data
        st.session_state['last_query']=text if mode=='Text description' else 'Your reference image'
    except Exception as exc:st.error(f'Search unavailable: {exc}')
def card(item,i,featured=False):
    with st.container(key=f'asset_card_{"featured" if featured else "result"}_{i}'):
        if featured:picture=item['image']
        elif BASE:picture=requests.get(BASE+item['thumbnail'],timeout=30).content
        else:picture=str(Path('data/images')/Path(item['thumbnail']).name)
        st.image(picture,width='stretch')
        category=item['categories'][0] if featured else item['category']
        st.markdown(f'<div class="card-category">{html.escape(category.replace("_"," "))}</div><div class="card-title" title="{html.escape(item["name"],quote=True)}">{html.escape(item["name"][:55])}</div>',unsafe_allow_html=True)
        if not featured:st.markdown(f'<div class="rank-score"><b>Match {i+1:02d}</b><span>Similarity {item["score"]:.3f}</span></div>',unsafe_allow_html=True)
        st.markdown(f'<div class="card-credit">By {html.escape(item["creator"])} · {html.escape(item["license"].upper())}</div>',unsafe_allow_html=True)
        st.link_button('View original asset ↗',item['source'],width='stretch')
if st.session_state.get('matches'):
    data=st.session_state['matches'];heading,clear=st.columns([5,1],vertical_alignment='center')
    with heading:
        st.markdown('<div class="section-label">SEARCH RESULTS</div><div class="section-heading">Your matches</div>',unsafe_allow_html=True)
        st.caption(f'Top matches for “{st.session_state["last_query"]}” · {len(data["results"])} assets · {data["server_ms"]:.0f} ms processing')
    with clear:st.button('Start over',on_click=reset,key='reset_search',type='tertiary')
    for start in range(0,len(data['results']),4):
        cols=st.columns(4,gap='medium')
        for offset,item in enumerate(data['results'][start:start+4]):
            with cols[offset]:card(item,start+offset)
else:
    st.markdown('<div class="section-label">A LITTLE INSPIRATION</div><div class="section-heading">Explore the collection</div><div class="section-sub">A few objects to spark your next search.</div>',unsafe_allow_html=True)
    featured=json.loads(Path('ui_assets/featured.json').read_text())
    for start in range(0,len(featured),4):
        cols=st.columns(4,gap='medium')
        for offset,item in enumerate(featured[start:start+4]):
            with cols[offset]:card(item,start+offset,featured=True)
with st.expander('About the collection and search'):
    st.write('AssetLens searches rendered previews of public 3D assets. Text and image searches return visual matches; similarity scores are not probabilities or guarantees of geometric accuracy. Each result links to its original source, creator, and recorded license. Check the source asset before using it in your own work.')
    st.write('The published evaluation uses public category labels and independently rendered reference views. It does not establish detailed attribute correctness. Some source labels and previews can be noisy.')
    st.markdown('[Results and evaluation](https://shreyagunjkar.github.io/assetlens/) · [Full source attribution](https://github.com/shreyagunjkar/assetlens/blob/main/ATTRIBUTION.csv)')
st.markdown('<div class="footer"><span>◇ AssetLens · Discover objects. Find inspiration.</span><span>Public collection · <a href="https://github.com/shreyagunjkar/assetlens">Built by Shreya Gunjkar ↗</a></span></div>',unsafe_allow_html=True)
