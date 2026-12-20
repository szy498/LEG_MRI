"""Author the requested Word table book with the bundled document runtime."""
from pathlib import Path
import json
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.section import WD_ORIENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

ROOT=Path(__file__).resolve().parents[1]

def font(run,size=10.5,bold=False,heading=False):
    run.font.name='Times New Roman';run.font.size=Pt(size);run.font.bold=bold;run.font.color.rgb=RGBColor(0,0,0)
    fonts=run._element.get_or_add_rPr().rFonts
    fonts.set(qn('w:eastAsia'),'SimHei' if heading else 'SimSun')
    if heading:fonts.set(qn('w:hint'),'eastAsia')

def paragraph(doc,text='',size=10.5,bold=False,style=None):
    p=doc.add_paragraph(style=style);p.paragraph_format.space_after=Pt(7);p.paragraph_format.line_spacing=1.15
    font(p.add_run(text),size,bold,style in ['Title','Heading 1','Heading 2'])
    return p

def heading(doc,text,page=False):
    p=paragraph(doc,text,14,False,'Heading 1');p.paragraph_format.page_break_before=page;p.paragraph_format.keep_with_next=True
    return p

def table(doc,headers,rows,widths,size=10.5,vertical_padding=65):
    tb=doc.add_table(rows=1,cols=len(headers));tb.autofit=False;tb.alignment=WD_TABLE_ALIGNMENT.CENTER
    props=tb._tbl.tblPr
    borders=OxmlElement('w:tblBorders')
    for edge in ['top','left','bottom','right','insideH','insideV']:
        b=OxmlElement('w:'+edge);b.set(qn('w:val'),'single');b.set(qn('w:sz'),'4');b.set(qn('w:color'),'D9D9D9');borders.append(b)
    props.append(borders)
    margins=OxmlElement('w:tblCellMar')
    for edge,val in [('top',vertical_padding),('bottom',vertical_padding),('left',80),('right',80)]:
        e=OxmlElement('w:'+edge);e.set(qn('w:w'),str(val));e.set(qn('w:type'),'dxa');margins.append(e)
    props.append(margins)
    for c,w in zip(tb.columns,widths):c.width=Inches(w)
    repeat=OxmlElement('w:tblHeader');tb.rows[0]._tr.get_or_add_trPr().append(repeat)
    allrows=[headers]+rows
    for idx,values in enumerate(allrows):
        cells=tb.rows[0].cells if idx==0 else tb.add_row().cells
        trpr=cells[0]._tc.getparent().get_or_add_trPr();trpr.append(OxmlElement('w:cantSplit'))
        for j,(cell,value,w) in enumerate(zip(cells,values,widths)):
            cell.width=Inches(w);cell.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
            p=cell.paragraphs[0];p.paragraph_format.space_after=Pt(0);p.paragraph_format.space_before=Pt(0);p.paragraph_format.line_spacing=1.06
            p.alignment=WD_ALIGN_PARAGRAPH.LEFT if (j==0 and w>2) or (j==1 and w>2) or (j==2 and w>3) else WD_ALIGN_PARAGRAPH.CENTER
            font(p.add_run(str(value)),size,bold=idx==0)
            if idx==0:
                shade=OxmlElement('w:shd');shade.set(qn('w:fill'),'E2F0EC');cell._tc.get_or_add_tcPr().append(shade)
    return tb
