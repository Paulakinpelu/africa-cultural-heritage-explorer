// Visualisations from real corpus/reference data only. No invented metrics.
(function(){
const COLORS=['#14532d','#b45309','#0369a1','#be185d','#7c3aed','#0f766e','#c2410c','#4d7c0f'];
const esc=s=>String(s).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const el=id=>document.getElementById(id);
function donut(data){let a=-Math.PI/2;const tot=data.reduce((s,x)=>s+x.value,0);
 const arcs=data.map((x,i)=>{const f=x.value/tot,a2=a+f*2*Math.PI;const large=f>.5?1:0;
  const p=(ang,r)=>[110+r*Math.cos(ang),110+r*Math.sin(ang)];const [x1,y1]=p(a,90),[x2,y2]=p(a2,90),[x3,y3]=p(a2,52),[x4,y4]=p(a,52);a=a2;
  return `<path d="M${x1} ${y1} A90 90 0 ${large} 1 ${x2} ${y2} L${x3} ${y3} A52 52 0 ${large} 0 ${x4} ${y4} Z" fill="${COLORS[i%8]}"><title>${esc(x.label)}: ${x.value} (${(f*100).toFixed(1)}%)</title></path>`}).join('');
 return `<svg viewBox="0 0 220 220" width="220" role="img" aria-label="Region donut chart">${arcs}<text x="110" y="115" text-anchor="middle" font-weight="700">${tot} cultures</text></svg>
 <div>${data.map((x,i)=>`<p><span style="color:${COLORS[i%8]}">■</span> ${esc(x.label)} — ${x.value} (${(x.value/tot*100).toFixed(1)}%)</p>`).join('')}</div>`}
function hbars(data,unit=''){const m=Math.max(...data.map(x=>x.value),1);
 return data.map((x,i)=>`<div class="row"><span>${esc(x.label)}</span><div class="bar" style="width:${x.value/m*100}%;background:${x.color||COLORS[i%8]}"></div><span>${(+x.value).toFixed(x.dec??0)}${unit}</span></div>`).join('')}
async function main(){
 const host=el('visualisations'); if(!host && !el('sculpture-viz'))return;
 let D=null; if(host){try{D=await(await fetch('data.json')).json()}catch(e){}} // sculpture page must not fetch the 1.48 MB corpus
 if(host&&D){
  const regions=Object.entries(D.corpus.regions).map(([label,value])=>({label,value}));
  const stop=new Set('the and for with from that this are was were has have had their they them then than into over under also such other more most many much been being which while where when what who whom its it is of in on to a an as at by or be not'.split(' '));
  const freq={}; D.docs.forEach(d=>(d.text.toLowerCase().match(/[a-z][a-z-]{2,}/g)||[]).forEach(w=>{if(!stop.has(w))freq[w]=(freq[w]||0)+1}));
  const words=Object.entries(freq).sort((a,b)=>b[1]-a[1]).slice(0,20).map(([label,value])=>({label,value}));
  const kw={}; D.docs.forEach(d=>d.keywords.forEach(k=>kw[k.term]=(kw[k.term]||0)+k.weight));
  const cloud=Object.entries(kw).sort((a,b)=>b[1]-a[1]).slice(0,60);
  const cmax=cloud[0][1];
  // stacked topic distribution per region (mean NMF topic share)
  const regTopics=regions.map(r=>{const docs=D.docs.filter(d=>d.region===r.label);
    return{label:r.label,vals:D.topics.map((t,j)=>docs.reduce((s,d)=>s+d.topics[j],0)/docs.length)}});
  const stacked=regTopics.map(r=>`<div class="row"><span>${esc(r.label)}</span><div style="display:flex;height:18px;border-radius:4px;overflow:hidden">${r.vals.map((v,j)=>`<div title="Topic ${j+1}: ${(v*100).toFixed(1)}%" style="width:${v*100}%;background:${COLORS[j]}"></div>`).join('')}</div><span>mean</span></div>`).join('')
   +`<p class="src">${D.topics.map((t,j)=>`<span style="color:${COLORS[j]}">■</span> Topic ${j+1} (${esc(t.terms.slice(0,3).map(x=>x.term).join(', '))})`).join(' · ')}</p>`;
  // similarity network: top-40 edges, circular layout grouped by region order
  const pairs=[];D.similarity.forEach((r,i)=>r.forEach((v,j)=>{if(j>i)pairs.push({i,j,v})}));
  const edges=pairs.sort((a,b)=>b.v-a.v).slice(0,40);
  const pos=D.docs.map((d,i)=>{const a=i/D.docs.length*2*Math.PI;return[320+270*Math.cos(a),320+270*Math.sin(a)]});
  const regIdx={};regions.forEach((r,i)=>regIdx[r.label]=i);
  const network=`<svg viewBox="0 0 640 640" style="width:100%;max-width:640px" role="img" aria-label="Similarity network">
   ${edges.map(e=>`<line x1="${pos[e.i][0]}" y1="${pos[e.i][1]}" x2="${pos[e.j][0]}" y2="${pos[e.j][1]}" stroke="#16a34a" stroke-opacity="${Math.min(1,e.v*2.5)}" stroke-width="${1+e.v*6}"><title>${esc(D.docs[e.i].name)}–${esc(D.docs[e.j].name)}: ${e.v.toFixed(3)}</title></line>`).join('')}
   ${D.docs.map((d,i)=>`<g><circle cx="${pos[i][0]}" cy="${pos[i][1]}" r="7" fill="${COLORS[regIdx[d.region]]}"><title>${esc(d.name)} (${esc(d.region)})</title></circle><text x="${pos[i][0]}" y="${pos[i][1]-10}" font-size="10" text-anchor="middle">${esc(d.name)}</text></g>`).join('')}</svg>
   <p class="src">Top 40 TF-IDF cosine edges of ${pairs.length} pairs; node colour = region (see donut legend). Hover for values.</p>`;
  // schematic region overview (not to geographic scale)
  const boxes={'North Africa':[230,10],'West Africa':[40,130],'East Africa':[420,130],'Central Africa':[230,250],'Southern Africa':[230,380]};
  const schematic=`<svg viewBox="0 0 640 500" style="width:100%;max-width:640px" role="img" aria-label="Schematic region overview">
   ${regions.map((r,i)=>{const[x,y]=boxes[r.label]||[0,0];const names=D.docs.filter(d=>d.region===r.label).map(d=>d.name).join(', ');
    return `<g><rect x="${x}" y="${y}" width="180" height="105" rx="14" fill="${COLORS[i]}" opacity="0.88"><title>${esc(names)}</title></rect>
    <text x="${x+90}" y="${y+42}" fill="#fff" font-weight="700" text-anchor="middle">${esc(r.label)}</text>
    <text x="${x+90}" y="${y+66}" fill="#fff" text-anchor="middle">${r.value} cultures</text></g>`}).join('')}</svg>
   <p class="src">Schematic layout only — not a map and not to geographic scale. Hover a region for its cultures.</p>`;
  // heritage-field coverage (sourced fields per culture, from enrichment)
  const FL={tribe_ethnic_group:'Tribe / ethnic group',language_dialects:'Language & dialects',folk_traditions:'Folk traditions',festivals:'Festivals',clothing:'Clothing',food:'Food',music_dance:'Music & dance',religion_beliefs:'Religion & beliefs',art_sculpture:'Art & sculpture',notable_sites:'Notable sites'};
  const cov=D.corpus.enrichment_coverage||{};
  const covBars=hbars(Object.entries(FL).map(([k,label])=>({label,value:cov[k]||0})).sort((a,b)=>b.value-a.value));
  const covRegion=regions.map(r=>{const docs=D.docs.filter(d=>d.region===r.label);
    const vals=Object.keys(FL).map(k=>docs.filter(d=>d.enrichment&&d.enrichment.fields[k]).length/docs.length);
    return `<div class="row"><span>${esc(r.label)}</span><div style="display:flex;gap:2px">${vals.map((v,j)=>`<div title="${esc(Object.values(FL)[j])}: ${Math.round(v*100)}% of ${r.label} cultures" style="flex:1;height:18px;border-radius:3px;background:rgba(20,83,45,${0.08+v*0.92})"></div>`).join('')}</div><span>share</span></div>`}).join('')
   +`<p class="src">Columns left to right: ${Object.values(FL).join(' · ')}. Darker = more cultures in the region have that field in their sourced article. Hover for exact shares.</p>`;
  const structCount=key=>{const c={};D.docs.forEach(d=>((d.enrichment||{}).structured||{})[key]?.forEach(v=>c[v]=(c[v]||0)+1));
    return Object.entries(c).sort((a,b)=>b[1]-a[1]).slice(0,12).map(([label,value])=>({label,value}))};
  const relBars=hbars(structCount('religion')), langBars=hbars(structCount('languages_spoken'));
  host.innerHTML=`
   <div class="grid"><div><h3>Cultures by region (donut)</h3>${donut(regions)}</div>
   <div><h3>Cultures by region (bars)</h3>${hbars(regions)}</div></div>
   <h3>Region overview (schematic)</h3>${schematic}
   <div class="grid"><div><h3>Most frequent corpus words</h3><p class="src">Raw counts across all ${D.corpus.documents} source texts, common stopwords removed.</p>${hbars(words)}</div>
   <div><h3>Keyword cloud (summed TF-IDF weight)</h3><p>${cloud.map(([w,v])=>`<span title="${esc(w)}: ${v.toFixed(3)}" style="font-size:${12+v/cmax*26}px;color:${COLORS[w.length%8]};margin:.15rem">${esc(w)}</span>`).join(' ')}</p></div></div>
   <h3>Heritage fields sourced per culture (of ${D.corpus.documents})</h3>
   <p class="src">Tribe, dialect, folklore, festivals, clothing, food, music/dance, religion, art/sculpture and notable sites quoted from each culture's Wikipedia article (CC BY-SA 4.0). A missing field means the sourced article did not cover it — nothing is filled in.</p>${covBars}
   <h3>Field coverage by region (share of cultures)</h3>${covRegion}
   <div class="grid"><div><h3>Religions (Wikidata labels, cultures counted)</h3>${relBars||'<p class=src>None recorded.</p>'}</div>
   <div><h3>Languages spoken (Wikidata labels, cultures counted)</h3>${langBars||'<p class=src>None recorded.</p>'}</div></div>
   <p class="src">Structured labels are Wikidata (CC0) and incomplete — absence means not recorded there, not absent in the culture.</p>
   <h3>Topic distribution by region (mean NMF share, stacked)</h3>${stacked}
   <h3>Similarity network (TF-IDF cosine)</h3>${network}
   <h3>Compare two cultures</h3>
   <p><select id="cmp-a" aria-label="First culture">${D.docs.map((d,i)=>`<option value="${i}">${esc(d.name)}</option>`).join('')}</select>
   <select id="cmp-b" aria-label="Second culture">${D.docs.map((d,i)=>`<option value="${i}"${i===4?' selected':''}>${esc(d.name)}</option>`).join('')}</select></p>
   <div id="cmp-out"></div>
   <p class="src">All charts are computed in your browser from data.json (the sourced corpus). Similarity = shared vocabulary in short source texts; no accuracy/coherence metrics are claimed.</p>`;
  const cmp=()=>{const a=D.docs[+el('cmp-a').value],b=D.docs[+el('cmp-b').value];
   const sim=D.similarity[+el('cmp-a').value][+el('cmp-b').value];
   // radar over 8 topic shares
   const pt=(vals,scale)=>vals.map((v,j)=>{const ang=j/vals.length*2*Math.PI-Math.PI/2;return[160+scale*v*Math.cos(ang),160+scale*v*Math.sin(ang)].join(',')}).join(' ');
   const radar=`<svg viewBox="0 0 320 320" width="320" role="img" aria-label="Topic radar comparison">
    ${[0.25,0.5,0.75,1].map(f=>`<polygon points="${pt(a.topics.map(()=>f),130)}" fill="none" stroke="#ddd"/>`).join('')}
    <polygon points="${pt(a.topics,130)}" fill="#14532d" fill-opacity="0.35" stroke="#14532d"/>
    <polygon points="${pt(b.topics,130)}" fill="#b45309" fill-opacity="0.35" stroke="#b45309"/>
    ${a.topics.map((v,j)=>{const ang=j/a.topics.length*2*Math.PI-Math.PI/2;return `<text x="${160+148*Math.cos(ang)}" y="${160+148*Math.sin(ang)}" font-size="11" text-anchor="middle">T${j+1}</text>`}).join('')}</svg>`;
   el('cmp-out').innerHTML=`<p><strong style="color:#14532d">${esc(a.name)}</strong> (${esc(a.region)}, ${a.words} words) vs
    <strong style="color:#b45309">${esc(b.name)}</strong> (${esc(b.region)}, ${b.words} words) — TF-IDF cosine similarity <strong>${sim.toFixed(3)}</strong></p>
    <div class="grid"><div><h4>Topic-mix radar (NMF shares)</h4>${radar}</div>
    <div><h4>Topic shares side by side</h4>${a.topics.map((v,j)=>`<div class="row"><span>Topic ${j+1}</span><div><div class="bar" style="width:${v*100}%;background:#14532d"></div><div class="bar" style="width:${b.topics[j]*100}%;background:#b45309"></div></div><span>${v.toFixed(2)}/${b.topics[j].toFixed(2)}</span></div>`).join('')}
    <h4>Top keywords</h4><p>${esc(a.name)}: ${a.keywords.slice(0,6).map(k=>esc(k.term)).join(', ')}</p>
    <p>${esc(b.name)}: ${b.keywords.slice(0,6).map(k=>esc(k.term)).join(', ')}</p></div></div>`};
  el('cmp-a').onchange=cmp;el('cmp-b').onchange=cmp;cmp();
 }
 const shost=el('sculpture-viz');
 if(shost){try{const S=await(await fetch('sculpture-references.json')).json();
  const byC={},byR={};S.references.forEach(r=>{byC[r.culture]=(byC[r.culture]||0)+1;byR[r.region]=(byR[r.region]||0)+1});
  shost.innerHTML=`<h3>Reference sculptures by culture</h3>${hbars(Object.entries(byC).sort((a,b)=>b[1]-a[1]).map(([label,value])=>({label,value})))}
   <h3>Reference sculptures by region</h3>${hbars(Object.entries(byR).sort((a,b)=>b[1]-a[1]).map(([label,value])=>({label,value})))}
   <div id="match-chart"><p class="src">Run “Identify likely origin” or “Match description” above and the match-score chart will appear here. Scores are cosine similarities, not probabilities or provenance.</p></div>`;
  const draw=()=>{const rows=[...document.querySelectorAll('#results .row, #text-results .row')];
   if(!rows.length)return;const data=rows.map(r=>({label:r.children[0].textContent.trim(),value:parseFloat(r.children[2].textContent)||0,dec:3})).filter(x=>x.label);
   if(data.length)el('match-chart').innerHTML='<h3>Match scores (cosine similarity)</h3>'+hbars(data)};
  const _r=el('results'); if(_r)new MutationObserver(draw).observe(_r,{childList:true});
 }catch(e){shost.textContent='Reference chart unavailable: '+e.message}}
}
document.addEventListener('DOMContentLoaded',main);
})();
