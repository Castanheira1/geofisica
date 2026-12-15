import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {spawnSync} from 'node:child_process';

const run=(cmd,args,cwd=process.cwd())=>spawnSync(cmd,args,{cwd,encoding:'utf8',timeout:180000,maxBuffer:8*1024*1024});
const git=(...args)=>{
  const r=run('git',args);
  if(r.status!==0) throw new Error('Git falhou: '+args[0]);
  return r.stdout;
};
const check=(ok,msg)=>{if(!ok) throw new Error(msg);};
const file=(p)=>typeof p==='string' && /^[a-zA-Z0-9_.@/ -]{1,220}$/.test(p) && !p.startsWith('/') && p.split('/').every(x=>x && x!=='.' && x!=='..' && !x.startsWith('-'));
const blob=(ref,p)=>run('git',['cat-file','-t',ref+':'+p]).stdout.trim()==='blob';
const from=(ref,p)=>git('show',ref+':'+p);
const planDir='.peneira/planos/';
const planRe=/^\.peneira\/planos\/[a-z0-9][a-z0-9-]{2,79}\.json$/;
const control=p=>p.startsWith('.peneira/')&&!planRe.test(p)||p.startsWith('.github/workflows/')||p==='AGENTS.md'||p.endsWith('/AGENTS.md')||p==='.github/CODEOWNERS'||p==='CODEOWNERS'||p==='docs/CODEOWNERS';
const docs=p=>/\.(md|pdf)$/i.test(p);
const tests=p=>/^(?:tests?\/|[^/]+\/tests?\/)|(?:\.test\.(?:m?js|cjs)|(^|\/)test_[^/]+\.py)$/.test(p);
const safeTest=(p)=>file(p)&&tests(p)&&/\.(?:[cm]?js|py)$/.test(p);
const same=(a,b)=>a.length===b.length&&[...a].sort().every((v,i)=>v===[...b].sort()[i]);
const cmd=(p,python)=>p.endsWith('.py')
  ? (python ? [python,['-m','pytest','-q','-m','not network',p]] : ['python3',[p]])
  : ['node',['--test',p]];
function preparePython(wt,ref,paths){
  if(!paths.some(p=>p.endsWith('.py'))||!blob(ref,'pytest.ini')) return null;
  check(blob(ref,'requirements-dev.txt'),'O projeto pytest requer requirements-dev.txt.');
  const dir=path.join(path.dirname(wt),'pytest-env');
  check(run('python3',['-m','venv',dir],wt).status===0,'Não criou o ambiente isolado do pytest.');
  const python=path.join(dir,'bin','python');
  const r=run(python,['-m','pip','install','--disable-pip-version-check','-r','requirements-dev.txt'],wt);
  check(r.status===0,'Dependências do pytest não instalaram; a regressão não foi validada.');
  return python;
}
function install(wt,ref){
  if(blob(ref,'package-lock.json')&&blob(ref,'package.json')){
    const r=run('npm',['ci','--ignore-scripts','--no-audit','--no-fund'],wt);
    check(r.status===0,'Não instalou as dependências Node; a regressão não foi validada.');
  }
}
function invoke(p,wt,python){
  const [ex,args]=cmd(p,python);
  const r=run(ex,args,wt);
  check(!r.error && Number.isInteger(r.status),'Não foi possível executar '+p);
  return {status:r.status,output:r.stdout+'\n'+r.stderr};
}
function worktree(ref,cb){
  const dir=fs.mkdtempSync(path.join(os.tmpdir(),'peneira-'));
  const wt=path.join(dir,'repo');
  try{git('worktree','add','--detach',wt,ref);return cb(wt);}
  finally{ if(fs.existsSync(wt)) run('git',['worktree','remove','--force',wt]);fs.rmSync(dir,{force:true,recursive:true}); }
}
function validate(baseArg,headArg){
  check(/^[a-f0-9]{40}$/.test(baseArg)&&/^[a-f0-9]{40}$/.test(headArg),'Informe os SHAs completos da base e do PR.');
  const base=git('merge-base',baseArg,headArg).trim(), head=headArg;
  const paths=git('diff','--no-renames','--name-only','-z',base,head,'--').split('\0').filter(Boolean);
  const preexisting=blob(base,'.peneira/validar.mjs');
  const policies=paths.filter(control);
  check(!preexisting||!policies.length,'Mudança na própria peneira/CI precisa de manutenção separada com revisão independente.');
  const isInstallPath=p=>p==='AGENTS.md'||p==='.github/workflows/peneira.yml'||p.startsWith('.peneira/');
  if(!preexisting&&paths.length&&paths.every(isInstallPath)) return console.log('Instalação da peneira: sem alteração de produto.');
  const source=paths.filter(p=>!control(p)&&!planRe.test(p)&&!docs(p)&&!tests(p));
  const plans=paths.filter(p=>planRe.test(p)&&!blob(base,p)&&blob(head,p));
  if(!source.length) return console.log('Sem alterações de código de produto.');
  check(plans.length===1,'Crie exatamente um plano novo em .peneira/planos/.');
  const raw=from(head,plans[0]);
  check(raw.length<=30000,'Plano grande demais.');
  const plan=JSON.parse(raw);
  check(plan && typeof plan==='object' && Array.isArray(plan.arquivos)&&plan.arquivos.every(file)&&same(plan.arquivos,source),'O plano deve listar exatamente os arquivos de produto alterados.');
  check(file(plan.dono)&&typeof plan.regra==='string'&&plan.regra.trim().length>=8&&blob(head,plan.dono),'Indique o arquivo dono existente no resultado e descreva a regra.');
  check(blob(base,plan.dono)||(typeof plan.motivoNovaRegra==='string'&&plan.motivoNovaRegra.trim().length>=24&&Array.isArray(plan.revisados)&&plan.revisados.some(p=>file(p)&&blob(base,p))),'Dono novo exige motivo e ao menos um arquivo relacionado da base.');
  check(safeTest(plan.regressao)&&paths.includes(plan.regressao)&&blob(head,plan.regressao),'A regressão deve ser um teste incluído ou alterado neste PR.');
  check(safeTest(plan.vizinho)&&plan.vizinho!==plan.regressao&&blob(base,plan.vizinho)&&blob(head,plan.vizinho)&&!paths.includes(plan.vizinho),'Indique um teste vizinho preexistente que não foi alterado.');
  check(typeof plan.diagnostico==='string'&&plan.diagnostico.trim().length>=8&&plan.diagnostico.length<=180&&!/[\r\n]/.test(plan.diagnostico),'Informe texto específico da asserção que deve falhar na base.');
  worktree(base,wt=>{
    install(wt,base);
    const p=path.join(wt,plan.regressao);
    fs.mkdirSync(path.dirname(p),{recursive:true});
    const resolved=fs.realpathSync(path.dirname(p));
    check(resolved===path.dirname(p)&&(!fs.existsSync(p)||!fs.lstatSync(p).isSymbolicLink()),'O teste não pode atravessar links.');
    fs.writeFileSync(p,from(head,plan.regressao));
    const python=preparePython(wt,base,[plan.regressao]);
    const red=invoke(plan.regressao,wt,python);
    check(red.status!==0&&red.output.includes(plan.diagnostico)&&/AssertionError|ERR_ASSERTION/.test(red.output)&&!(/ERR_MODULE_NOT_FOUND|ModuleNotFoundError|SyntaxError/.test(red.output)),'Na base, o teste não falhou pela asserção esperada.');
  });
  worktree(head,wt=>{
    install(wt,head);
    const python=preparePython(wt,head,[plan.regressao,plan.vizinho]);
    check(invoke(plan.regressao,wt,python).status===0,'A regressão não passou com a correção.');
    check(invoke(plan.vizinho,wt,python).status===0,'O fluxo vizinho falhou com a correção.');
  });
  console.log('Peneira: regra identificada; falhou na base; regressão e vizinho passaram.');
}
function before(term){
  check(typeof term==='string'&&term.trim().length>=2&&term.length<=120,'Informe um termo para procurar no código.');
  const r=run('git',['grep','-n','-I','-F','-e',term,'--']);
  check(r.status===0||r.status===1,'Busca indisponível.');
  const rows=r.stdout.split('\n').filter(Boolean);
  for(const [label,select] of [['Código',p=>!docs(p)&&!tests(p)],['Testes',tests],['Documentação',docs]]){
    const group=rows.filter(l=>select(l.split(':',1)[0]));
    console.log(label+': '+group.length);console.log(group.slice(0,35).join('\n'));
  }
}
try{const [op,...args]=process.argv.slice(2);if(op==='antes')before(args[0]);else if(op==='validar')validate(...args);else throw Error('Use antes <termo> ou validar <baseSHA> <headSHA>.');}
catch(e){console.error('Peneira: '+e.message);process.exitCode=1;}
