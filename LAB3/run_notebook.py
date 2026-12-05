from pathlib import Path
import nbformat
from nbclient import NotebookClient
root=Path(__file__).resolve().parent
cells=[]
for part in (root/'lab3_source.py').read_text(encoding='utf-8-sig').split('# %%')[1:]:
    if part.startswith(' [markdown]'):
        text='\n'.join(line[2:] if line.startswith('# ') else line[1:] if line.startswith('#') else line for line in part.split('\n',1)[1].splitlines())
        cells.append(nbformat.v4.new_markdown_cell(text))
    else:
        cells.append(nbformat.v4.new_code_cell(part.strip()))
nb=nbformat.v4.new_notebook(cells=cells,metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}})
client=NotebookClient(nb,timeout=600,resources={'metadata':{'path':str(root)}},kernel_name='python3')
try:
    client.execute()
finally:
    nbformat.write(nb,root/'lab3.ipynb')
errors=[o for c in nb.cells for o in c.get('outputs',[]) if o.output_type=='error']
assert not errors,errors
print('ALL CELLS OK:',sum(c.cell_type=='code' for c in nb.cells),'code cells')
