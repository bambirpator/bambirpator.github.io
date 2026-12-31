// Runs the page's own search and weigh() on every human placement, so fitting and play see the same facts.
// Usage: node features.js tetris.html work
const {chromium}=require('playwright'),fs=require('fs');(async()=>{const page=require('path').resolve(process.argv[2]),S=process.argv[3];
const data=JSON.parse(fs.readFileSync(S+'/human.json')),b=await chromium.launch(),K=4;
const parts=await Promise.all(Array.from({length:K},async(_,k)=>{const pg=await b.newPage();pg.on('pageerror',e=>console.log(e.message));await pg.goto('file://'+page);
return pg.evaluate(ds=>{window.requestAnimationFrame=()=>0;cfg.mode='league';newGame();const F=[],meta=[];for(const d of ds){
 const rows=d.board.map(r=>r.reduce((m,c,x)=>c?m|1<<x:m,0)),dirty=d.board.map(r=>r.includes(2)?1:0),U=t=>t&&t.toUpperCase();
 const it=consider({rows,dirty,type:U(d.now),x:d.now==='o'?4:3,y:VISIBLE+1,r:0,hold:U(d.held),queue:d.queue.map(U),b2b:d.b2b,combo:d.combo,incoming:d.incoming});
 let c=[],v;do{v=it.next();c=v.value||c}while(!v.done);
 const key=JSON.stringify(d.cells.map(q=>q.join()).sort());let t=-1,t2=-1;c.forEach((o,i)=>{const cells=SHAPES[o.type][o.r].map(([a,w])=>[o.x+a,o.y-w].join()).sort();if(JSON.stringify(cells)===key&&o.type===U(d.piece)){t2=i;if((SPINS[o.spin]||'none')===(d.spin==='normal'?'full':d.spin))t=i}});
 if(t<0)t=t2;meta.push([c.length,t,d.round,d.i]);for(const o of c)F.push(...o.facts)}
 const f=new Float32Array(F),u=new Uint8Array(f.buffer);let s='';for(let i=0;i<u.length;i+=30000)s+=String.fromCharCode(...u.subarray(i,i+30000));return {meta,b:btoa(s)}},data.map((d,i)=>({...d,i})).filter((_,i)=>i%K===k))}));
await b.close();fs.writeFileSync(S+'/feat.json',JSON.stringify(parts.flatMap(p=>p.meta)));fs.writeFileSync(S+'/feat.bin',Buffer.concat(parts.map(p=>Buffer.from(p.b,'base64'))));
const m=parts.flatMap(p=>p.meta);console.log(m.length,'unmatched',m.filter(x=>x[1]<0).length)})()
