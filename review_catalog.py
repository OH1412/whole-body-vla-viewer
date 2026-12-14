"""Read the published clip index together with persistent, per-representation human decisions."""
from contextlib import closing, contextmanager, ExitStack
import csv
from datetime import datetime, timezone
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory

PENDING = '人工复审池'
GRADES = ('A', 'B', 'C', PENDING)
CATEGORIES = ('手部精细操作', '上肢手臂动作', '下肢脚部动作', '全身协同动作', '静态姿态动作', '交流与表意动作', '动作待辨')
SOURCES = {'PHUMA': 'PHUMA', 'BONES-SEED': 'BONESEED', 'Humanoid Everyday': 'Human Everyday'}


PATH_FIELDS = ('major','family','action','detail')


@lru_cache(maxsize=1)
def source_branches(path, stamp):
    # The published summary has one row per path and source, regardless of clip count.
    branches = {}
    with path.open(encoding='utf-8-sig', newline='') as stream:
        for row in csv.DictReader(stream):
            branch = tuple(row[k] for k in ('动作大类','动作组','动作类型','具体任务或动作'))
            for depth, value in enumerate(branch):
                branches.setdefault((row['来源'],branch[:depth]),set()).add(value)
    return {k:tuple(sorted(values)) for k,values in branches.items()}


def episode_key(path):
    p = Path(path)
    if p.suffix == '.mp4':
        return f'data/{p.parts[-3]}/{p.stem}.parquet'
    return p.as_posix()


def clip_id(entry):
    source = SOURCES[entry.dataset]
    container, member = ('PHUMA/data.zip', entry.key)
    if source == 'BONESEED':
        container = f'bones-seed/{entry.variant}.tar.gz'
    elif source == 'Human Everyday':
        container, member = 'humanoid-everyday-partial/' + episode_key(entry.key), ''
    return hashlib.sha256('\0'.join((source, container, member)).encode()).hexdigest()[:24]


class Catalog:
    def __init__(self, folder, decisions=None):
        self.folder = Path(folder)
        self.index = self.folder / '归档/总索引.sqlite'
        self.decisions = decisions or self.folder / '人工终审.sqlite'

    @contextmanager
    def connect(self, snapshot=False):
        if not self.index.is_file():
            raise FileNotFoundError(f'找不到统一分类索引 {self.index}')
        with closing(sqlite3.connect(self.decisions, uri=True, timeout=15)) as db:
            db.row_factory = sqlite3.Row
            db.execute('ATTACH DATABASE ? AS base', (self.index.as_uri() + '?mode=ro',))
            db.execute('''CREATE TABLE IF NOT EXISTS decisions(
                id TEXT PRIMARY KEY, grade TEXT NOT NULL, categories TEXT NOT NULL,
                recommendation TEXT NOT NULL, note TEXT NOT NULL, updated TEXT NOT NULL)''')
            if snapshot:
                with closing(sqlite3.connect(':memory:',uri=True)) as memory:
                    db.backup(memory)
                    memory.row_factory = sqlite3.Row
                    memory.execute('ATTACH DATABASE ? AS base', (self.index.as_uri() + '?mode=ro',))
                    yield memory
            else:
                yield db

    @staticmethod
    def has_paths(db):
        return db.execute("SELECT 1 FROM base.sqlite_master WHERE name='action_paths'").fetchone() is not None

    def facet_values(self, field, parents=(), source=''):
        columns=PATH_FIELDS
        if source and field in columns:
            summary=self.index.parent/'动作目录/层级总表.csv'
            if summary.is_file() and len(parents)==columns.index(field):
                stat=summary.stat()
                return source_branches(summary,(stat.st_ino,stat.st_size,stat.st_mtime_ns)).get((source,tuple(parents)),())
        with self.connect() as db:
            if not self.has_paths(db):
                return []
            if field=='object':
                return [r[0] for r in db.execute('SELECT DISTINCT object FROM base.clip_objects ORDER BY object')]
            depth=columns.index(field)
            if len(parents)!=depth or not all(parents):
                return []
            where=' AND '.join(col+'=?' for col in columns[:depth])
            sql='SELECT DISTINCT '+field+' FROM base.action_paths'+(' WHERE '+where if where else '')+' ORDER BY '+field
            return [r[0] for r in db.execute(sql,parents)]

    def get(self, key):
        with self.connect() as db:
            row = db.execute('''SELECT c.*, d.grade AS human_grade, d.categories AS human_categories,
                d.recommendation AS human_recommendation, d.note AS human_note, d.updated
                FROM base.clips c LEFT JOIN decisions d USING(id) WHERE c.id=?''', (key,)).fetchone()
            paths,objects=[],[]
            if row and self.has_paths(db):
                paths=[tuple(r) for r in db.execute("""SELECT p.major,p.family,p.action,p.detail FROM base.clip_paths x
                       JOIN base.action_paths p ON p.id=x.path_id WHERE x.clip_id=? ORDER BY 1,2,3,4""",(key,))]
                objects=[r[0] for r in db.execute('SELECT object FROM base.clip_objects WHERE clip_id=? ORDER BY object',(key,))]
        if row is None:
            return None
        item = dict(row,action_paths=paths,objects=objects)
        item['auto_categories'] = item['categories'] = json.loads(item['categories'])
        item['auto_grade'] = item['grade']
        item['auto_recommended_grade'] = item['recommended_grade']
        item['evidence'] = json.loads(item['evidence'])
        if item['updated']:
            item.update(grade=item['human_grade'], categories=json.loads(item['human_categories']),
                        recommended_grade=item['human_recommendation'])
            item['semantic_status'] = '推荐' if item['grade'] == PENDING else '人工确认'
            item['verified_quality'] = row['verified_quality'] if item['grade'] == PENDING else item['grade']
        return item

    def grades_for_page(self, keys):
        if not keys or not self.index.is_file():
            return {}
        placeholders=','.join('?' for _ in keys)
        with self.connect() as db:
            return dict(db.execute(f"""SELECT c.id,coalesce(d.grade,c.grade) FROM base.clips c
                    LEFT JOIN decisions d USING(id) WHERE c.id IN ({placeholders})""",keys))

    def save(self, key, grade, categories, recommendation, note):
        cats = list(dict.fromkeys(categories))
        if grade not in GRADES or recommendation not in GRADES[:3] or not cats or set(cats)-set(CATEGORIES):
            raise ValueError('请选择等级和至少一个动作类别')
        if grade == PENDING and not note.strip():
            raise ValueError('请填写待复审的原因')
        with self.connect() as db, db:
            if not db.execute('SELECT 1 FROM base.clips WHERE id=?', (key,)).fetchone():
                raise ValueError('找不到原始索引记录')
            db.execute('INSERT OR REPLACE INTO decisions VALUES (?,?,?,?,?,?)',
                       (key, grade, json.dumps(cats, ensure_ascii=False), recommendation,
                        note.strip(), datetime.now(timezone.utc).isoformat()))

    def rows(self, db, *, source='', grade='', category='', keyword='', recommendation='', scope='', major='', family='', action='', detail='', object_name='', include_paths=False, representation='', library_keys=False, words=(), props_only=False, limit=-1, offset=0):
        # Separate the two branches so the large baseline still uses its grade and category indexes.
        selects, args = [], []
        path_conditions=[(k,v) for k,v in [('major',major),('family',family),('action',action),('detail',detail)] if v]
        available=self.has_paths(db)
        if (path_conditions or object_name) and not available:
            return iter(())
        for human in (True, False):
            table = 'decisions d JOIN base.clips c USING(id)' if human else 'base.clips c'
            route, cats = ('d.grade', 'd.categories') if human else ('c.grade', 'c.categories')
            rec = 'd.recommendation' if human else 'c.recommended_grade'
            where = [] if human else ['NOT EXISTS(SELECT 1 FROM decisions d WHERE d.id=c.id)']
            for field, value in [('c.source', source), ('c.representation', representation), (route, grade), (rec, recommendation)]:
                if value:
                    where.append(field + '=?')
                    args.append(value)
            if scope in ('未人工终审','已人工终审'):
                if human != (scope=='已人工终审'):
                    where.append('0')
            elif scope:
                where.append(route+'=?')
                args.append(PENDING)
                if scope=='只核动作':
                    where.append('c.verified_quality IS NOT NULL')
                elif scope=='只核质量':
                    # A human's pending override can change categories and reopen semantics.
                    where.append("0" if human else "c.semantic_status='已确定' AND c.verified_quality IS NULL")
                else:
                    raise ValueError(scope)
            if category:
                where.append('EXISTS(SELECT 1 FROM json_each(d.categories) WHERE value=?)' if human
                             else 'c.id IN (SELECT clip_id FROM base.categories WHERE category=?)')
                args.append(category)
            if path_conditions:
                parts=' AND '.join('p.'+col+'=?' for col,_ in path_conditions)
                where.append('c.id IN (SELECT x.clip_id FROM base.action_paths p JOIN base.clip_paths x ON x.path_id=p.id WHERE '+parts+')')
                args.extend(v for _,v in path_conditions)
            if object_name:
                where.append('c.id IN (SELECT clip_id FROM base.clip_objects WHERE object=?)')
                args.append(object_name)
            if props_only:
                where.append("EXISTS(SELECT 1 FROM base.clip_objects o WHERE o.clip_id=c.id)" if available
                             else "coalesce(json_extract(c.evidence,'$.props'),'0') NOT IN ('','0')")
            for word in words:
                haystack="c.motion_id||' '||c.member||' '||c.container||' '||c.original_label"
                terms=[f"instr(lower(replace({haystack},'_',' ')),?)"]
                args.append(word.replace('_',' ').lower())
                if available:
                    terms.append("EXISTS(SELECT 1 FROM base.clip_objects o WHERE o.clip_id=c.id AND instr(lower(o.object),?))")
                    args.append(word.lower())
                    if not word.isascii():
                        terms.append("c.id IN (SELECT x.clip_id FROM base.action_paths p JOIN base.clip_paths x ON x.path_id=p.id WHERE instr(p.major||p.family||p.action||p.detail,?))")
                        args.append(word)
                where.append('('+' OR '.join(terms)+')')
            if keyword and len(keyword)==24 and all(ch in '0123456789abcdef' for ch in keyword.lower()):
                where.append('c.id=?')
                args.append(keyword.lower())
            elif keyword:
                terms=['c.id=?','instr(lower(c.motion_id),lower(?))','instr(lower(c.original_label),lower(?))']
                args.extend([keyword]*3)
                if available and not keyword.isascii():
                    terms.extend(["c.id IN (SELECT x.clip_id FROM base.action_paths p JOIN base.clip_paths x ON x.path_id=p.id WHERE instr(p.major||p.family||p.action||p.detail,?))",
                                  "c.id IN (SELECT clip_id FROM base.clip_objects WHERE instr(object,?))"])
                    args.extend([keyword,keyword])
                where.append('('+' OR '.join(terms)+')')
            marker = 'd.updated' if human else 'NULL'
            note = 'd.note' if human else 'NULL'
            extras = ''
            if include_paths and available:
                extras = """, (SELECT group_concat(title,' | ') FROM (SELECT p.major||' › '||p.family||' › '||p.action||' › '||p.detail AS title
                        FROM base.clip_paths x JOIN base.action_paths p ON p.id=x.path_id WHERE x.clip_id=c.id ORDER BY title)) AS action_paths,
                        (SELECT group_concat(object,' | ') FROM base.clip_objects o WHERE o.clip_id=c.id) AS objects"""
            elif include_paths:
                extras = ", '' AS action_paths, '' AS objects"
            if library_keys:
                key='c.container' if source==SOURCES['Humanoid Everyday'] else 'c.member'
                fields=f'{key}, {route}'
            else:
                fields=f"""c.id,c.source,c.motion_id,c.representation,c.container,c.member,
                    {route} AS grade,{cats} AS categories,{rec} AS recommended_grade,
                    {marker} AS updated,{note} AS human_note,c.reason,c.original_label{extras}"""
            query=f'SELECT {fields} FROM {table}'
            if where:
                query += ' WHERE ' + ' AND '.join(where)
            selects.append(query)
        return db.execute(' UNION ALL '.join(selects) + ' LIMIT ? OFFSET ?', [*args,limit,offset])

    def search(self, **filters):
        with self.connect() as db:
            return [dict(row) for row in self.rows(db, **filters)]

    def export(self):
        """Publish one coherent folder snapshot only after every reference has been written."""
        dest = self.folder / '终审导出'
        dest.mkdir(exist_ok=True)
        with TemporaryDirectory(dir=dest) as temp:
            stage = Path(temp) / 'archive'
            for grade in GRADES:
                (stage / grade).mkdir(parents=True)
            writers = {}
            with self.connect(snapshot=True) as db, ExitStack() as files:
                for row in self.rows(db,include_paths=True):
                    cats = json.loads(row['categories'])
                    for cat in cats:
                        folder = stage / row['grade'] / cat / row['source']
                        if folder not in writers:
                            folder.mkdir(parents=True)
                            stream = files.enter_context((folder/'索引.csv').open('w', newline='', encoding='utf-8-sig'))
                            writers[folder] = csv.writer(stream)
                            writers[folder].writerow(['clip_id','来源','动作组','表示','归档','所有类别','推荐等级','原始标签','自动判据','终审备注','终审时间','源文件','包内成员','自动动作目录','物体'])
                        writers[folder].writerow([row['id'],row['source'],row['motion_id'],row['representation'],
                            row['grade'],' / '.join(cats),row['recommended_grade'],row['original_label'],row['reason'],
                            row['human_note'],row['updated'],row['container'],row['member'],row['action_paths'],row['objects']])
            final = dest / datetime.now().strftime('%Y%m%d-%H%M%S-%f')
            stage.rename(final)
        return final
