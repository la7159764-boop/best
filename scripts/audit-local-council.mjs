// Usage: node scripts/audit-local-council.mjs [output.json]
import {createServer} from 'vite'
import {writeFileSync} from 'node:fs'
const server=await createServer({server:{middlewareMode:true,watch:null,hmr:false},define:{localStorage:'undefined'},optimizeDeps:{noDiscovery:true}})
try {
  const p=await server.ssrLoadModule('/src/services/projects.ts')
  const {STUDENT_PERSONAS,recommendTeachers,buildRecommendedLineup}=await server.ssrLoadModule('/src/services/personas.ts')
  const {replayCases}=await server.ssrLoadModule('/src/services/replay.ts')
  const roleIds=p.defaultLocalCatalog.roles.filter(r=>r.id!=="T10_wellbeing").map(r=>r.id)
  const base={major:'软件工程',grade:2,goal:'时间有限，科研复现与工程实践先选哪个？',weeklyHours:8,maxTurns:6,courses:['数据结构','操作系统'],background:'独立做过课程项目，没有论文经验。',constraints:['周末有一整天可用，周中只有零散时间']}
  const make=(change={},order=roleIds)=>{
    const config={...base,...change}
    const id=p.createLocalProject(config,order)
    const sim=p.getLocalSimulation(id)
    const final=sim.snapshots.at(-1)
    const teachers=final.turns.filter(t=>t.roleId!==roleIds[0])
    const ranked=recommendTeachers(config,p.defaultLocalCatalog.roles)
    return {id,teachers,config,first:teachers.filter(t=>t.round===1).map(t=>t.roleId),all:teachers.map(t=>t.roleId),
      recommended:buildRecommendedLineup(ranked,config).roleIds,contents:teachers.map(t=>t.text),result:sim.result,
      student:final.turns.filter(t=>t.roleId===roleIds[0]).map(t=>t.text)}
  }
  const a=make()
  const variants={
    schedule:make({constraints:['周六周日全天值班，完全不可用，只能在工作日投入。']}),
    goal:make({goal:'只准备下周的前端实习面试，怎么讲清课程项目？'}),
    short:make({weeklyHours:2,constraints:['周末全天值班，只能工作日投入。']}),
    urgent:make({background:'专业课挂科，面试在明天，非常焦虑。'}),
    order:make({},[roleIds[0],...roleIds.slice(1).reverse()])
  }
  const compare=Object.fromEntries(Object.entries(variants).map(([k,v])=>[k,{
    sameTexts:v.contents.filter((s,i)=>s===a.contents[i]).length,teacherCount:v.contents.length,
    first:v.first,recommended:v.recommended,unchangedOrder:v.all.join()===a.all.join(),
    student2:v.student[1],firstText:v.contents[0],last:v.contents.at(-1)}]))
  const follow=[]
  for(const [directive,msg] of [['weekly_plan','我每周只能用两小时，周末没有时间，帮我拆成本周清单。'],['compare','我对比的是科研与开发，二选一哪个更好？'],['risk_check','有哪些风险需要避坑？']]){
    const m=make({weeklyHours:2})
    const sim=p.getLocalSimulation(m.id)
    const original=sim.snapshots.at(-1).turns.map(t=>t.text).slice(1)
    p.appendLocalFollowUp(m.id,msg,{directive})
    const immediately=sim.snapshots[sim.frame].turns.slice(2)
    const replies=immediately.map(t=>({teacher:t.roleId,text:t.text,source:t.decision.evidenceIds.map(e=>sim.evidence.find(x=>x.id===e)?.label)}))
    const remaining=sim.snapshots.at(-1).turns.slice(2+immediately.length)
    follow.push({directive,msg,replies,originalFuture:original.length,unchanged:remaining.filter((t,i)=>t.text===original[i]).length})
  }
  const m=make()
  const changed=p.getLocalSimulation(m.id)
  const original=changed.snapshots.at(-1).turns.slice(1).map(t=>t.text)
  p.appendLocalFollowUp(m.id,'原来每周八小时，现在只有两小时，周末必须值班，请重新排期。',{directive:'weekly_plan'})
  const immediately=changed.snapshots[changed.frame].turns
  const after=changed.snapshots.at(-1).turns.slice(immediately.length)
  const revision={replies:immediately.slice(2).map(t=>t.text),hours:changed.snapshots.at(-1).config.weeklyHours,
    originalFuture:original.length,unchanged:after.filter((t,i)=>original[i]===t.text).length}
  const replay=replayCases.map(c=>{
    const last=c.snapshots.at(-1),teacherIds=last.roles.filter(r=>r.type==='teacher').map(r=>r.id)
    const teachers=last.turns.filter(t=>teacherIds.includes(t.roleId))
    return {title:c.title,turns:last.turns.length,teacherTurns:teachers.length,avgLen:Math.round(teachers.reduce((n,t)=>n+t.text.length,0)/teachers.length),
      distinctMentors:new Set(teachers.map(t=>t.roleId)).size,linked:teachers.filter(t=>t.decision.evidenceIds.length>0).length,
      urls:c.evidence.filter(e=>e.sourceUrl).map(e=>e.sourceUrl),example:teachers[0]?.text}
  })
  const personas=STUDENT_PERSONAS.map(st=>{
    const input={...st,goal:st.confusion,constraints:[st.riskFocus]}
    const candidates=recommendTeachers(input,p.defaultLocalCatalog.roles)
    return {name:st.name,percent:candidates[0].matchPercent,picks:buildRecommendedLineup(candidates,input).roleIds}
  })
  const summary={base:{first:a.first,recommended:a.recommended,total:a.contents.length,unique:new Set(a.contents).size,studentAsks:a.student.length,uniqueStudentAsks:new Set(a.student).size},compare,follow,revision,replay,personas}
  writeFileSync(process.argv[2] ?? 'local-council.json',JSON.stringify(summary,null,2))
  console.log(JSON.stringify({base:summary.base,compare:Object.fromEntries(Object.entries(compare).map(([k,v])=>[k,[v.sameTexts,v.unchangedOrder,v.first,v.recommended]])),follow,revision,replay:replay.map(({example,...v})=>v),personas},null,1))
} finally {await server.close()}
