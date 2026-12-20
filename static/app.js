const $=s=>document.querySelector(s);
for(const button of document.querySelectorAll('nav button')){
  button.onclick=()=>{
    $('nav .active').classList.remove('active');
    button.classList.add('active');
    document.querySelectorAll('section').forEach(el=>el.hidden=el.id!==button.dataset.page);
  };
}
async function score(body,json=false){
  const headers={'X-FraudLens':'local'};
  if(json)headers['Content-Type']='application/json';
  const r=await fetch('/score',{method:'POST',headers,body});
  const data=await r.json();
  if(!r.ok)throw Error(data.error||'Could not score this input.');
  return data;
}
function reset(){
  $('#result').hidden=true;
  $('#message').textContent='Submit a transaction to see the model score.';
}
const form=$('#check');
form.oninput=reset;
if($('#routine')){
  $('#routine').onclick=()=>{form.reset();reset()};
  $('#unusual').onclick=()=>{
    const values=[890,2,1850,8,9,24,1,1,1];
    form.querySelectorAll('input,select').forEach((field,i)=>field.value=values[i]);
    reset();
  };
}
form.onsubmit=async event=>{
  event.preventDefault();
  reset();
  const input=JSON.stringify(Object.fromEntries(new FormData(form)));
  try{
    const data=await score(input,true);
    if(input!==JSON.stringify(Object.fromEntries(new FormData(form))))return;
    $('#message').textContent=data.review?'Flagged for review':'Below review cutoff';
    $('#result').hidden=false;
    $('#risk').textContent=data.score.toFixed(4);
    $('.bar div').style.width=(data.score*100)+'%';
    $('.bar div').style.background=data.review?'#de692f':'#00876f';
  }catch(e){$('#message').textContent=e.message}
};
let rows=[];
$('#file').onchange=()=>{$('#results').hidden=true;$('#status').textContent='';rows=[]};
$('#upload').onsubmit=async event=>{
  event.preventDefault();
  $('#results').hidden=true;
  $('#status').textContent='Processing…';
  const file=$('#file').files[0];
  $('#upload button').disabled=true;
  $('#file').disabled=true;
  try{
    if(file.size>4194304)throw Error('Choose a CSV under 4 MB.');
    const data=await score(file);
    rows=data.rows.map((r,i)=>({...r,row:i+1})).sort((a,b)=>b.score-a.score);
    $('#status').textContent=rows.length+' transactions scored · '+rows.filter(x=>x.review).length+' flagged for review';
    const body=$('#results tbody');body.replaceChildren();
    for(const r of rows.slice(0,100)){
      const tr=body.insertRow();
      tr.insertCell().textContent=r.row;
      tr.insertCell().textContent=r.score.toFixed(5);
      const td=tr.insertCell();
      td.textContent=r.review?'Review':'Below cutoff';
      td.className=r.review?'bad':'good';
    }
    $('#results').hidden=false;
  }catch(e){$('#status').textContent=e.message}
  finally{$('#upload button').disabled=false;$('#file').disabled=false}
};
$('#download').onclick=()=>{
  const csv=['row,model_score,review',...rows.map(r=>[r.row,r.score,Number(r.review)].join(','))].join('\r\n');
  const a=document.createElement('a');
  a.href=URL.createObjectURL(new Blob([csv],{type:'text/csv'}));
  a.download='fraudlens-results.csv';a.click();
  setTimeout(()=>URL.revokeObjectURL(a.href),1000);
};
const tradeoffs=JSON.parse($('#tradeoffs').textContent);
const slider=$('#threshold');
slider.max=tradeoffs.length-1;
slider.oninput=()=>{
  const x=tradeoffs[Number(slider.value)];
  $('#cut').textContent=x.cut.toFixed(4);
  const stats=[(x.caught+x.false_alarms)+' alerts',x.caught+' fraud cases caught',
    x.missed+' fraud cases missed',x.false_alarms+' false alarms'];
  $('.totals').replaceChildren(...stats.map(s=>{const v=document.createElement('span');v.textContent=s;return v}));
};
$('#restore').onclick=()=>{
  slider.value=tradeoffs.findIndex(x=>x.cut===Number(slider.dataset.selected));
  slider.oninput();
};
$('#restore').click();
