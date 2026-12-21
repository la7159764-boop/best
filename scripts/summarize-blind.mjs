// Join only after each reviewer has submitted an independent score sheet.
import { readFileSync } from 'node:fs'
const [comparison, ...sheets] = process.argv.slice(2)
if (!comparison || !sheets.length) throw new Error('node scripts/summarize-blind.mjs comparison.json review1.json [review2.json ...]')
const read = path => JSON.parse(readFileSync(path, 'utf8'))
const { results } = read(comparison)
const byId = new Map(results.map(r=>[r.blind_id,r]))
const arms = Object.fromEntries([...new Set(results.map(r=>r.arm))].map(arm => [arm,[]]))
const count = n => Number.isInteger(n) && n >= 0
const score = n => count(n) && n >= 1 && n <= 5
const mean = values => values.length ? values.reduce((a,b)=>a+b,0)/values.length : null
for(const sheet of sheets){
  const seen = new Set()
  for(const row of read(sheet)){
    const item = byId.get(row.id)
    if(!item || seen.has(row.id)) throw new Error('评阅编号无效或重复 ' + row.id)
    seen.add(row.id)
    if(row.complete !== true) continue
    if(!score(row.executable) || (item.replies.length>1 ? !score(row.role_distinctness) : row.role_distinctness!=null)
       || ![row.new_contributions,row.duplicates,row.infeasible].every(count)
       || !(row.facts==null && row.supported==null || count(row.facts)&&count(row.supported)&&row.supported<=row.facts))
      throw new Error('请检查评阅数据 ' + row.id)
    arms[item.arm].push(row)
  }
}
const report = { reviewers:sheets.length, arms:{} }
for(const [arm,rows] of Object.entries(arms)) {
  const total = key=>rows.reduce((sum,r)=>sum+(r[key]??0),0)
  const average = key=>mean(rows.map(r=>r[key]).filter(v=>v!=null))
  report.arms[arm]={ ratings:rows.length, cases:new Set(rows.map(r=>r.id)).size,
    actionableMean:average('executable'), distinctnessMean:average('role_distinctness'),
    contributionsMean:average('new_contributions'), duplicatesMean:average('duplicates'),
    infeasibleMean:average('infeasible'), claims:total('facts'), supported:total('supported'),
    supportRate:total('facts') ? total('supported')/total('facts') : null }
}
console.log(JSON.stringify(report,null,2))
