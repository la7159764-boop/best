// Build a self-contained, offline form. It never reads comparison.json or embeds the arm key.
import { readFileSync, writeFileSync } from 'node:fs'
const [, , source, output] = process.argv
if (!source || !output) throw new Error('node scripts/build-blind-review.mjs blind.json review.html')
const entries = JSON.parse(readFileSync(source, 'utf8')).map(({id,question,answers})=>({
  id, question, answers:answers.map(s=>s.replace(/[赵钱孙李周吴郑王陈何张刘杨黄徐许林冯朱胡郭马罗高][老师教授]{2}/gu,'导师')),
}))
const data = JSON.stringify(entries).replaceAll('<','\\u003c')
writeFileSync(output,`<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>智晤圆桌 · 匿名评阅</title>
<style>
*{box-sizing:border-box}body{background:#f6f6f2;color:#192e35;font:16px/1.65 system-ui,sans-serif;margin:0}
main{max-width:780px;margin:auto;padding:22px 20px 110px}h1{font:700 30px/1.4 "Microsoft YaHei",sans-serif;margin:3px 0}h2{font-size:20px}small,b,output{color:#00675e;font-weight:700}
header{border-bottom:2px solid #143536;padding-bottom:14px}p{margin:8px 0}section{border-top:1px solid #ccd9d5;padding:15px 0;white-space:pre-wrap;overflow-wrap:anywhere}
form{background:white;padding:20px;border:1px solid #dce5e3;border-radius:12px}label{display:flex;gap:10px;align-items:center;justify-content:space-between;padding:9px 0;flex-wrap:wrap}input,select,textarea,button{font:inherit;border:1px solid #b1c7c1;border-radius:7px;background:white;color:inherit;padding:8px}input,select{max-width:100%;width:165px}textarea{width:100%;min-height:76px}button{cursor:pointer;padding:9px 13px}button:disabled{opacity:.4}button:last-child{background:#00675e;color:white}footer{background:#f6f6f2;position:fixed;bottom:0;left:0;right:0;border-top:1px solid #ccd9d5;display:flex;justify-content:center;gap:8px;padding:12px 6px}summary{cursor:pointer;color:#00675e}#status{font-size:14px}
</style>
<main>
<header><small>智晤圆桌　/　匿名评阅</small><h1>这份建议能帮学生做决定吗？</h1>
<p>独立评阅每组答案。请根据具体内容打分，同一种说法换个措辞只算一次贡献。没有依据的经历、学校规定或时间安排请在备注指出。</p>
<details><summary>评分说明与保存方式</summary><p>1 分表示没有可用步骤或无法区分不同判断，3 分表示可部分执行或有部分互补，5 分表示步骤可验收或每位发言者都提供了新判断。独立贡献指新增的行动、依据、风险或替代方案。单条回答的角色区分度留空。若没有可核实的外部事实，引用两栏均留空。</p><p>表单不联网，浏览器只在当前页面暂存。可随时导出进度，刷新会清空这次评阅。请勿填写个人身份信息。</p></details></header>
<h2><output id="counter"></output>　<span id="question"></span></h2>
<div id="answers"></div>
<form id="form">
<label>独立贡献数<input type="number" name="new_contributions" min="0" step="1" required></label>
<label>重复建议数<input type="number" name="duplicates" min="0" step="1" required></label>
<label>违反时间或条件的计划数<input type="number" name="infeasible" min="0" step="1" required></label>
<label>可执行度<select name="executable" required></select></label>
<label>角色区分度<select name="role_distinctness"></select></label>
<label>需要引文的外部事实数<input type="number" name="facts" min="0" step="1"></label>
<label>有引文支持的事实数<input type="number" name="supported" min="0" step="1"></label>
<label>判断依据与建议<textarea name="notes" placeholder="哪项条件改变了决定？哪些要求无法同时完成？"></textarea></label>
<p id="status" role="status"></p>
</form>
<footer><button id="prev">上一组</button><button id="next">下一组</button><button id="save">导出评阅</button></footer></main>
<script>
const rows=${data}, $=id=>document.getElementById(id),form=$('form'), responses=rows.map(r=>({id:r.id,complete:false}))
let index=0
for (const sel of form.querySelectorAll('select')) {
  sel.add(new Option('请选择',''))
  for(let i=1;i<=5;i++)sel.add(new Option(i+' 分',i))
}
function capture(){
 const dto=responses[index]
 for(const el of form.elements)dto[el.name]=el.disabled||el.value===''?null:el.name==='notes'?el.value:Number(el.value)
 const bad=(dto.facts==null)!==(dto.supported==null)||dto.supported>dto.facts
 form.elements.supported.setCustomValidity(bad?'请同时填写两项事实数量，支持数不能超过事实总数。':'')
 dto.complete=form.checkValidity()
 $('status').textContent='已完成 '+responses.filter(r=>r.complete).length+' / '+rows.length+' 组'+(bad?'　请检查事实数量。':'')
}
function show(){
 const row=rows[index]
 $('counter').textContent=row.id+' / '+rows.length
 $('question').textContent=row.question
 $('answers').replaceChildren(...row.answers.map((answer,i)=>{
  const block=document.createElement('section'), title=document.createElement('b')
  title.textContent='发言 '+(i+1)
  block.append(title,document.createElement('br'),answer)
  return block
 }))
 const roles=form.elements.role_distinctness
 roles.disabled=row.answers.length===1
 roles.required=!roles.disabled
 roles.options[0].textContent=roles.disabled?'单条不适用':'请选择'
 for(const el of form.elements) el.value=responses[index][el.name]??''
 $('prev').disabled=index===0
 $('next').disabled=index===rows.length-1
 capture();scrollTo(0,0)
}
form.oninput=capture
form.onsubmit=e=>e.preventDefault()
$('prev').onclick=()=>{index--;show()}
$('next').onclick=()=>{index++;show()}
$('save').onclick=()=>{
 capture()
 const a=document.createElement('a')
 a.href=URL.createObjectURL(new Blob([JSON.stringify(responses,null,2)],{type:'application/json'}))
 a.download='council-review-'+Date.now()+'.json'
 a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000)
}
show()
</script></html>`)
