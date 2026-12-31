// Plays the bot against itself in the real page and compares it with the replays.
// Usage: node compare.js tetris.html work [games]
const {chromium}=require('playwright'),fs=require('fs');const stats=log=>{let top=0,holes=0,q=0,s=0,sp=0,cl=0,att=0,dug=0,hi=0,low=0,digP=0,digR=0,deepC=0,n=log.length;
for(const x of log){const h=Array(10).fill(0);x.after.forEach((b,y)=>{for(let c=0;c<10;c++)if(b>>c&1)h[c]=y+1});let ho=0;for(let c=0;c<10;c++)for(let y=0;y<h[c];y++)if(!(x.after[y]>>c&1))ho++;
top+=Math.max(...h);holes+=ho;att+=x.attack;dug+=x.dug;if(x.lines){cl++;if(x.lines==4)q++;else if(x.spin=='none'&&x.lines<3)s++;if(x.spin!='none')sp++}
if(Math.max(...h)<=5)low++;if(Math.max(...h)>=12)hi++;if(x.g){digP++;digR+=x.dug}}
return {pieces:n,avgTop:+(top/n).toFixed(1),low:+(low/n).toFixed(2),high:+(hi/n).toFixed(2),holes:+(holes/n).toFixed(1),clearsPerPiece:+(cl/n).toFixed(2),smallClears:+(s/cl).toFixed(2),quads:+(q/cl).toFixed(2),spins:+(sp/cl).toFixed(2),APP:+(att/n).toFixed(2),dugPer100:+(100*dug/n).toFixed(0),dugPer100WhileDigging:+(100*digR/digP).toFixed(0)}}
(async()=>{
const page=require('path').resolve(process.argv[2]),N=+process.argv[4]||8,b=await chromium.launch();
const one=async i=>{const p=await b.newPage();p.on('pageerror',e=>/network/.test(e.message)||console.log('ERR',e.message));await p.goto('file://'+page);return p.evaluate(()=>{window.requestAnimationFrame=()=>0;cfg.mode='league';cfg.leagueType='versus';cfg.volume=0;cfg.botSpeed=1.9;newGame();phase='playing';const A=g,B=g.rival;A.bot={speed:1.9};A.piece=null;const log=[];
 const lp=lockPiece;lockPiece=()=>{const a=g.attack,d=g.dug,l=g.lines,p=g.piece,sp=detectSpin(p),G=g.board.some(r=>r.includes('garbage'));const type=p.type;const w=g;lp();log.push({after:w.board.slice(0,26).map(r=>r.reduce((m,c,x)=>c?m|1<<x:m,0)),lines:w.lines-l,dug:w.dug-d,attack:w.attack-a,spin:sp||'none',g:G})};
 g=A;spawn(nextType());g=B;spawn(nextType());
 while(!A.lost&&!B.lost&&A.time<180000)for(const x of [A,B]){g=x;searchFor(Infinity);stepBot(1);if(x.lost)break}return {log,time:A.time}})};
const r=await Promise.all(Array.from({length:N},(_,i)=>one(i)));await b.close();
const human=JSON.parse(fs.readFileSync(process.argv[3]+'/human.json')).map(x=>({...x,g:x.board.some(r=>r.includes(2))}));
console.log('bot round seconds',r.map(x=>Math.round(x.time/1000)).join(' '));console.table({people:stats(human),bot:stats(r.flatMap(x=>x.log))})})()
