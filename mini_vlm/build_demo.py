import json
from pathlib import Path
def code(src):
    return dict(cell_type='code',metadata={},outputs=[],execution_count=None,source=src.splitlines(True))
cells=[dict(cell_type='markdown',metadata={},source=['# Mini VLM / 4つの入出力を試す\n無料のCPUランタイムで上から実行する。実行ごとに一時フォルダを作る。図の行は元画像、復元、文章から生成、編集の正解、編集結果の順。']),
code('import sys, tempfile, subprocess\nfrom pathlib import Path\nwork = Path(tempfile.mkdtemp())\nprint(work)')]
for name in ['data.py','model.py','train.py','evaluate.py']:
    body=Path(name).read_text(encoding='utf-8-sig')
    cells.append(code(f'work.joinpath("{name}").write_text({body!r}, encoding="utf8")'))
cells += [code("subprocess.run([sys.executable,'-u','train.py'],cwd=work,check=True)"),
code("""from IPython.display import display, Image
import json
subprocess.run([sys.executable,'evaluate.py'],cwd=work,check=True)
results = work/'results'
stats = json.loads((results/'metrics.json').read_text())
print(json.dumps(stats,indent=2))
for name in ['comparison.png','caption_inputs.png','guidance.png']:
    print(name)
    display(Image(filename=str(results/name)))"""),
code("""import matplotlib.pyplot as plt
steps, t2t, t2i, i2t, i2i = zip(*stats['losses'])
for name, values in zip(['T2T','T2I','I2T','I2I'], [t2t,t2i,i2t,i2i]):
    plt.plot(steps, values, label=name)
plt.xlabel('Step')
plt.ylabel('Validation loss')
plt.legend()
plt.show()""")]
nb=dict(cells=cells,nbformat=4,nbformat_minor=4,metadata=dict(kernelspec=dict(name='python3',display_name='Python 3',language='python')))
for cell in cells[1:]:
    compile(''.join(cell['source']),'demo','exec')
Path('demo.ipynb').write_text(json.dumps(nb,ensure_ascii=False,indent=2),encoding='utf8')
