"""Request-scoped application guidance. No file names or code supplied by a model."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
import re


@dataclass(frozen=True)
class Skill:
    terms: tuple[str, ...]
    tools: tuple[str, ...]
    guide: str


# Only reviewed project text goes to the model. The old workflow catalog is
# useful for identities and aliases, but its shell commands, paths, scheduler
# advice and legacy role names are not runtime capabilities.
def _skill(terms, tools, guide):
    return Skill(tuple(terms.split('|')), tuple(tools.split()), guide)


_MEMBRANE_GUIDANCE = """膜材料 C2H4/C2H6 专项由 analyst 执行，按实际目标选择已配置模型，工具参数查 get_tool_schema。
种子名称存在疑问时，lookup_membrane_seed 可直接查目录及相近名。精确名不存在时返回结果和可选名称，改名需用户确认。ml_membrane_design 可筛档案、重建、列种子或新编辑。未知种子可先 list_seeds，按需要 frank_wolfe 预选，
下游编辑节点用 input_path 绑定种子清单，seed_count 控制取几个种子，top_k 控制每个种子编辑数。
edit 自动完成 PORMAKE 构建及结构核对，同时提供原种子 CIF 和基准。rebuild 只用于档案回放。
ml_membrane_surrogate 用设计结果预测吸附与方向扩散，默认同批复评父结构。比值最低要求取指定门槛和对应父结构比值的较大值，保留率按回执的 reference_basis 说明，
单 CIF 仅扩散。ml_unimof_predict 可独立对同批结构预测等摩尔 298 K 标称 1 bar 吸附。
两种推理可并行读取同一设计产物，Uni-MOF 同批复评父结构。筛选结论可直接依据原生输出汇总给用户。每个节点独立 output_dir，唯一输出 membrane_result.json，
下游 input_bindings.input_path 指向直接上游的 output_index 0。用 inspect_workflow_result 核对。
档案字段按来源原样引用，未知同条件或母体证据的保留率只标档案报告值。Uni-MOF 仅在同批有母体预测时才能另算保留率。
档案筛选由原生工具读取已配置数据，勿手工搜索底层分片。CSV 派生指标用下游沙盒读取 {step_id.output_dir}/membrane_result.json 的 result.candidates，声明所需列。
区分档案分值、重建、新预测和物理验证。保留率需同模型同条件基准。零合格也是筛选结论，
未授权时不得放宽门槛。用户明确给出空集时另一组筛选条件时，把第二组完整比例写进初始档案节点 fallback_thresholds（字段与第一组相同），以 screening_rounds 核对每轮门槛和数量。后续只分析实际返回行，无需单独提交第二个筛选。两气体比值不等于实测膜选择性。按要求报告分歧、适用域和验证需求。"""


SKILLS = {
    'parallel-task-executor': _skill('DAG|任务图|工作流|并行|并发|多步骤|改参数|改为|修改后续|workflow|in parallel',
        'task_line_query record_workflow_draft propose_workflow_patch apply_workflow_patch',
        'Separate independent branches. For edits preserve active attempts and verified ancestors. Change only affected future nodes, then check the applied revision.'),
    'harness': _skill('harness|工具注册|技能注册', 'get_tool_schema run_project_regressions',
        'Check both registry definitions and role exposure. An entry alone does not establish an executable workflow.'),
    'software-delivery': _skill('software delivery|上线验收|前端测试|软件回归', 'run_project_regressions build_project_frontend',
        'Reproduce the original user interaction. Verify restart, resume and isolation with independent cases.'),
    'overview': _skill('膜分离|membrane separation|分离机理|渗透选择性', '',
        'Separate equilibrium uptake, directional transport and permeation. Check matched temperature, pressure, composition, units and reference states before comparison.'),
    'cif': _skill('CIF|晶胞|结构文件|超胞|supercell', 'find_cif inspect_path expand_cell',
        'Resolve the exact structure and identity. For nonorthogonal cells check perpendicular face spacings against the cutoff before choosing repetitions.'),
    'paper': _skill('下载论文|下载文献|download paper|arxiv|pdf url', 'download_scientific_file read_scientific_document',
        'Read an accessible source only when needed. Retain its URL or DOI and distinguish abstract, excerpt and full text.'),
    'literature-rag': _skill('文献检索|查文献|查找文献|找论文|检索论文|literature search|research papers',
        'query_literature read_scientific_document', 'Use returned source metadata and inspected content. Do not infer access to a full text from a search result.'),
    'adsorption': _skill('GCMC|RASPA|Henry|亨利|巨正则|蒙特卡洛|吸附等温线|adsorption isotherm',
        'run_gcmc_isotherm run_gcmc_batch run_henry validate_gcmc_results analyze_gcmc_screening',
        'Select a single isotherm, screening batch or dilute Henry calculation by the target. Check charge, guest model, units and sampling. Inspect the actual RASPA output and completion marker.'),
    'jobs': _skill('Slurm|排队|作业|队列|调度|job status|scheduler|任务状态', 'list_my_jobs check_job diagnose_job assess_job_resources',
        'Match owner, attempt and scheduler ID. Pending or UNKNOWN is not a failure. Reconcile before retry. Never use a new submission to check status.'),
    'results': _skill('结果文件|结果收集|读取结果|收集结果|原始结果|inspect results|result files',
        'inspect_workflow_result inspect_run inspect_path', 'Read the native receipt of the current attempt and check corresponding artifacts. Separate missing, failed, partial and successful outputs.'),
    'nature-figure': _skill('绘图|画图|作图|出图|带图|分面图|分面展示|柱形图|柱状图|折线图|热图|散点图|图表|可视化|plot|figure|chart|faceted|scatter|bar chart',
        'generate_result_figures read_result_guidance plot_result_code',
        'Bind figure sources to verified data steps. Preserve the user’s style, units and comparisons. Review actual PNGs and revise visible defects using the previous attempt.'),
    'nature-reader': _skill('精读|论文解读|解读论文|解读文献|阅读文献|read paper|read pdf',
        'read_scientific_document', 'Link observations to inspected sections, tables and figures. Mark unavailable text explicitly.'),
    'nature-citation': _skill('引用|参考文献|文献支持|citation|bibliography|DOI',
        'query_literature read_scientific_document', 'Use only consulted references. A DOI or link is sufficient for citation. Require actual content for claims of agreement.'),
    'nature-writing': _skill('写报告|报告|论文写作|撰写|成文|report|manuscript|摘要',
        'generate_scientific_report read_result_guidance',
        'Use an owned output path and cite source steps. Depend on reviewed figures only when requested. Distinguish model predictions from observations and state missing validation.'),
    'analysis': _skill('定量分析|结果分析|候选排序|保留率|筛选结果|rank candidates|retention|结果比较',
        'inspect_workflow_result analyze_gcmc_screening analyze_cdft_screening analyze_diffusion_msd',
        'Join by structure and condition, never row order. State denominator and units. Keep excluded candidates and explain an empty screen without relaxing thresholds.'),
    'charge': _skill('电荷|PACMAN|PACMOF|charge assignment|framework charge',
        'run_pacman_charge validate_framework_charges', 'Validate the charged CIFs and expected cell charge before dependent simulations. Do not replace an explicit charge source with a force field.'),
    'cdft': _skill('cDFT|经典流体吸附|经典密度泛函|classical density functional',
        'run_cdft analyze_cdft_screening prepare_cdft_partial_recovery',
        'Classical fluid density is distinct from electronic DFT. Preserve the pressure or density basis. For pipeline, omit expected_outputs or declare one final results.csv file. The runtime collects it and binds downstream readers to the verified job directory. Interpret the legacy MOF column as a material ID. Check native minimization_trace before claiming monotonicity. Keep converged rows and flag failures. Only retry unresolved materials under the approved method.'),
    'pore-analysis': _skill('Zeo++|zeopp|PLD|LCD|比表面积|孔径|孔隙率|孔体积|空隙率|pore volume|void fraction|pore size',
        'run_pore_analysis inspect_runtime', 'Zeo++ properties=diameters returns LCD (Di) and PLD (Df) together via -ha -res. Use this for diameter-only work and derived metrics, omit probe_radius and n_samples. Use properties=surface for accessible surface area and density. Use properties=all for volume or void fraction. Select requested columns per material for delivery. Keep the probe radius separate and report sampling settings and units. Check the configured executable before submission.'),
    'material-props': _skill('结构特征|元素组成|特征提取|material features|extract features|元素比例',
        'extract_features build_mof_database', 'Select a single CIF or a batch. Verify feature names, units and missing structures before joining labels.'),
    'interaction': _skill('结合能|吸附能|binding energy|interaction energy',
        'calc_binding_energy', 'State the energy convention, guest identity and reference configuration. A binding estimate cannot substitute for an isotherm.'),
    'md-optimize': _skill('MD|LAMMPS|分子动力学|退火|几何优化|molecular dynamics|MSD|均方位移',
        'run_md_optimize analyze_diffusion_msd inspect_runtime',
        'Check configured LAMMPS and MPI, force field and ensembles. Use the DAG for submission. '
        'The resource agent applies authenticated Slurm constraints separately and sets MPI ranks from allocated CPUs. '
        'Keep scheduler settings out of run_md_optimize arguments. Inspect the allocation receipt rather than backend code. '
        'For MD thermodynamic series alone select thermo_only=true. Keep CIF export for geometry or structure consumers. '
        'Read the production block of thermo_history.json separately from minimization and final run 0. '
        'Thermo samples are not integration counts or unwrapped coordinates for guest MSD.'),
    'xtb-optimize': _skill('xTB|GFN1|GFN2|半经验优化', 'run_xtb_optimize inspect_runtime',
        'Verify the input molecule, total charge, GFN level, fresh output path and final geometry.'),
    'guest-forcefield': _skill('客体力场|力场参数|guest force field|guest forcefield|OPLS|UFF|LigParGen',
        'discover_forcefield inspect_forcefield build_guest_forcefield',
        'Inspect the requested version and atom types. Keep guest and framework charges separate. Do not infer conversion support from a parameter table.'),
    'string-tst': _skill('String-TST|String TST|string method|TST|过渡态|迁移势垒|扩散势垒|最小能量路径|migration barrier',
        'run_string_tst run_external_potential', 'Verify the guest, potential, direction and endpoints. A barrier alone is insufficient for a diffusion coefficient.'),
    'structure-gen': _skill('PORMAKE|构建结构|生成结构|结构生成|生成MOF|生成COF|generate structures',
        'generate_structure stage_cif_subset', 'Check building blocks, topology, requested count and size limit. Track generated CIF identities and validate actual yield.'),
    'external-potential': _skill('TuTraSt|外势|势能场|external potential|Vext',
        'run_external_potential', 'Check cell, grid, guest and force field identity before reusing a potential field.'),
    'vasp-dft': _skill('VASP|电子结构|能带|电子密度|electronic structure', 'run_vasp',
        'Check the declared setup versus submission action. Preserve exchange-correlation, k-point and convergence settings.'),
    'membrane-design': _skill('COF 档案|COF档案|膜筛选|保留率|吸附比|扩散比|archive screen|逆向设计|反向设计|Frank-Wolfe|Frank–Wolfe|inverse design|去单 F|单 F 移除|种子|linker edit|Uni-MOF|UniMOF',
        'ml_membrane_design ml_membrane_surrogate ml_unimof_predict lookup_membrane_seed',
        _MEMBRANE_GUIDANCE),
    'paired-comparison': _skill('配对比较|预测误差|配对误差|RMSE|MAE|paired comparison|prediction error',
        'compare_paired_metrics',
        'Align structures, gas, temperature, pressure, composition and measurement basis before comparing. '
        'Keep missing rows in an outer join and use unique condition keys. Report paired coverage by gas. '
        'Use an analyst DAG node for the numerical comparison. A gas label alone cannot identify '
        'a pure or mixed feed. Preserve unknown experimental and simulation conditions as unknown. '
        'A simulation reference is not experimental validation or membrane permeability.'),
    'machine-learning': _skill('机器学习|主动学习|模型训练|训练权重|不确定性采样|active learning|machine learning|训练模型|随机森林|random forest',
        'ml_template_plan ml_active_learning_plan ml_train ml_predict ml_active_learning ml_inspect_result ml_append_labels',
        'Establish label and feature provenance. Separate acquisition, actual label collection and retraining. Keep held-out evaluation independent.'),
    'sandbox-analysis': _skill('沙盒|自定义分析|sandbox|自定义处理|数据转换|转换成csv|转换为csv|复用脚本|reuse script|CSV|导出数据|自定义指标',
        'run_analysis_sandbox', 'For each requested statistic trace the expression, units, denominator and filtering order. '
        'Disclose ambiguous definitions and include alternatives under distinct labels. Verify exported metrics independently. '
        'Check CSV column names exactly before declaring units. A Python deliverable should be imported and exercised on a second input in isolation. '
        'For online discovery use official package metadata or API documentation and store a URL, HTTP status and installed version. '
        'Use a native function for the scientific step. For extra calculations or columns pass the upstream output in input_files[].path using {step_id.output_dir}/filename. Read the declared /inputs/<input_id>.<suffix> and write fresh /output files. Validate before handoff. Rebind and review any prior script.'),
    'workflow-recovery': _skill('失败|重试|修复|卡住|报错|恢复任务|断点续跑|failed|retry|recover|stalled',
        'inspect_runtime diagnose_job recovery_state repair_workflow_runtime_inputs requeue_local_preparation',
        'Distinguish preflight, submitted job, output validation and delivery failures. Inspect the current failed call, preserve valid branches and verify a relevant change before requesting a bounded retry.'),
}


TOOL_NAME = 'discover_skills'
SCHEMA = {
    'description': ('Read advisory project skills and current tool owners. Use a short scientific query, '
                    'tool name or skill ID. Empty input lists skills. output_format optionally checks '
                    'current-session scripts and learned recipes from this account. Use csv for CSV output, regardless of input type. Pass an exact recipe_sha256 to inspect untrusted code once. Does not execute or authorize.'),
    'schema': {'type': 'object', 'additionalProperties': False, 'properties': {
        'query': {'type': 'string', 'maxLength': 1024},
        'recipe_sha256': {'type': 'string', 'pattern': '^[0-9a-f]{64}$', 'minLength': 64, 'maxLength': 64},
        'output_format': {'type': 'string', 'enum': ['csv', 'json', 'txt', 'file']},
    }},
}


@lru_cache(maxsize=1)
def _aliases():
    from bimem_agent.catalog import skill_index
    return {alias.casefold(): key for key, row in skill_index().items() if key in SKILLS
            for alias in row.get('aliases', []) if re.fullmatch('[a-z0-9-]+', alias)}


@lru_cache(maxsize=256)
def _pattern(term):
    # An ASCII term can touch a Chinese word, but MD must not match a .md file.
    left = r'(?<![a-z0-9_.])' if term[0].isascii() else ''
    right = r'(?![a-z0-9_])' if term[-1].isascii() else ''
    return re.compile(left + re.escape(term) + right, re.I)


def _delivery_text(text):
    """Suppress only negated presentation requests, never infer execution permission."""
    return re.sub(
        r'(?:不需要|不要|不用|无需|不必|不生成|不写|不画|不做|\b(?:no|without|do not (?:make|write|generate))\s+)'
        r'(?:再|另行|另|额外|生成|输出|制作|撰写|写|画|提供|任何|[、与或及和/ ]|\band\b|\bor\b|'
        r'图表|绘图|画图|出图|图片|图|报告|文献|参考文献|plots?\b|figures?\b|reports?\b|charts?\b)+',
        ' ', text, flags=re.I)


def match(query, *, tool=None, limit=4):
    text = query.strip()[:2048]
    if not text and not tool:
        return []
    exact = _aliases().get(text.casefold(), text.casefold())
    ranked = []
    delivery = _delivery_text(text)
    for key, spec in SKILLS.items():
        score = 0
        if key == exact or _pattern('$' + key).search(text) or ('-' in key and _pattern(key).search(text)):
            score = 200
        elif tool in spec.tools or any(_pattern(name).search(text) for name in spec.tools):
            score = 120
        else:
            target = delivery if key.startswith('nature-') else text
            score = sum(10 + min(12, len(t)) for t in spec.terms if _pattern(t).search(target))
        if score:
            # Generic coordination hints must not crowd out a concrete method.
            penalty = 8 if key in {'jobs', 'overview', 'parallel-task-executor'} and score < 120 else 0
            ranked.append((score - penalty, key))
    return [key for _, key in sorted(ranked, key=lambda row: -row[0])[:limit]]


def _card(key, registry):
    from .defns import AGENT_REGISTRY
    spec = SKILLS[key]
    tools = {}
    for name in spec.tools:
        if not callable(getattr(registry, 'get', None)) or registry.get(name) is None:
            continue
        owners = [role for role, agent in AGENT_REGISTRY.items() if name in agent.function_map()]
        if owners:
            tools[name] = owners
    facts = {'id': key, 'guide': spec.guide, 'tools': tools}
    raw = json.dumps(facts, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode()
    return {**facts, 'sha256': hashlib.sha256(raw).hexdigest()}


def discover(registry, query='', output_format=None, recipe_sha256=None):
    """No project paths, scheduler calls or user state are needed for discovery."""
    reply = {'ok': True, 'read_only': True, 'execution_authority': False,
             'note': 'Guidance only. Check current schemas, scope, approval and installation separately.'}
    if not query.strip() and output_format is None and recipe_sha256 is None:
        return {**reply, 'skills': sorted(SKILLS), 'aliases': dict(_aliases())}
    keys = match(query)
    if output_format and 'sandbox-analysis' not in keys:
        keys = ['sandbox-analysis', *keys[:3]]
    return {**reply, 'matches': [_card(key, registry) for key in keys],
            'script_candidate': None}


def session_discover(session, query='', output_format=None, recipe_sha256=None):
    result = discover(session.registry, query, output_format, recipe_sha256)
    if (output_format or recipe_sha256) and session._runtime_snapshot and session._evidence_root:
        from .watch_context import get_context
        from .workspace import session_root
        from .sandbox_recipe import sandbox_recipe_candidate
        ctx = get_context()
        if not ctx.get('username') or not ctx.get('conv_id'):
            return result
        root = session_root()
        if session._evidence_root != root / 'evidence':
            return result
        state = session._runtime_snapshot() or {}
        library = getattr(session, '_recipe_library', None)
        if library:
            # Only persist the summary. The next provider request can re-open one
            # exact reference after verifying its call, source and current scope.
            matches, _ = library.lookup(session, state, query, output_format, recipe_sha256, summaries_only=True)
            result['learned_recipes'] = matches
            if recipe_sha256 and matches:
                result['inspect_recipe'] = recipe_sha256
        if not recipe_sha256 and all(state.get(k) == ctx[k] for k in ('username', 'conv_id')):
            recipe = sandbox_recipe_candidate(root, state, output_format)
            if recipe:
                result['script_candidate'] = {**recipe, 'script_path': str(root / recipe['script_path'])}
    return result


def project(session, agent, runtime):
    """Plan from the current question. For an incident use its bound tool only.

    This projection is transient. Its short identities can be logged, never used
    as evidence, never treated as a workflow edit, and never replayed as a goal.
    """
    role = agent.name
    if role == 'supervisor' and getattr(session, '_review_skill_tool', None):
        tool = session._review_skill_tool
        keys = dict.fromkeys(['workflow-recovery', *match('', tool=tool, limit=2)])
        return [_card(key, session.registry) for key in keys], []
    if (role not in {'lead-orchestrator', 'analyst', 'adsorption', 'communicator', 'operations', 'patcher'}
            or TOOL_NAME not in agent.function_map() or getattr(session, '_resource_review_tools', None)):
        return [], []
    nodes = runtime.get('nodes') or {}
    failed_tools = [(n.get('contract') or {}).get('tool') for n in nodes.values()
                    if isinstance(n, dict) and n.get('status') in {'failed', 'validation_failed', 'uncertain'}]
    if failed_tools and (role in {'patcher', 'operations'} or
                         role == 'lead-orchestrator' and (session._control_source or {}).get('origin') == 'system'):
        keys = ['workflow-recovery']
        for tool in dict.fromkeys(t for t in failed_tools if isinstance(t, str)):
            keys.extend(match('', tool=tool, limit=1))
            if len(set(keys)) >= 4:
                break
    else:
        query = session.context.get('scientific_review_question') or session.goal_contract.active_goal
        if not isinstance(query, str) or not query.strip():
            return [], []
        keys = match(query, limit=4)
    keys = list(dict.fromkeys(keys))[:4]
    cards = [_card(key, session.registry) for key in keys]
    schemas = []
    if (role == 'lead-orchestrator' and session._current_line_id and not session.goal_contract.approved_nodes
            and not session.context.get('workflow_draft') and session.goal_contract.execution_mode == 'workflow'):
        # Supply one unambiguous native definition per matched area. A dedicated
        # schema call remains available for optional or larger interfaces.
        remaining = 8192
        exposed = agent.function_map()
        for card in cards:
            if card['id'] in {'jobs', 'workflow-recovery', 'parallel-task-executor'}:
                continue
            # Broad analysis matches do not identify a particular simulator.
            # Prefer specific tools selected by a domain or output skill.
            if card['id'] == 'analysis' and len(cards) > 1:
                continue
            for name in card['tools']:
                if name in exposed or any(s['name'] == name for s in schemas):
                    continue
                definition = session.registry.get(name).to_claude_schema()
                cost = len(json.dumps(definition, ensure_ascii=False, separators=(',', ':')))
                if cost <= remaining:
                    schemas.append(definition)
                    remaining -= cost
                break
    return cards, schemas


def context_view(cards):
    if not cards:
        return ''
    view = [{k: c[k] for k in ('id', 'guide', 'tools')} for c in cards]
    return ('\n[PROJECT SKILLS · advisory only, tool owners are planning candidates]\n'
            + json.dumps(view, ensure_ascii=False, separators=(',', ':')))


def event_guidance(event, registry):
    """Only server-curated guidance for a failed tool. Never echo event text."""
    payload = event.get('payload') or {}
    tool = (payload.get('failed_call') or {}).get('tool')
    keys = ['workflow-recovery']
    if isinstance(tool, str) and callable(getattr(registry, 'get', None)) and registry.get(tool):
        keys += match('', tool=tool, limit=2)
    return context_view([_card(key, registry) for key in dict.fromkeys(keys)])
