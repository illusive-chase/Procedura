"""Build four fixed CAD comparisons from archived OpenSCAD programs."""
import argparse
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / 'bench/outputs/codex-custom-astra-high-curve739-cad8/Single-view/wo_texture/procedura'
WORK = ROOT / 'bench/outputs/vf-fixed-four'
CASES = {'dome': '007e3e6a3e', 'sphere': '0f75d92570', 'cup': '048b465665', 'tower': '00f0470b09'}
VARIANTS = ('base', 'pose', 'single', 'joint', 'negative')

EAR = '''
module ear() {
    path = [[40.5, .32], [60, .32], [75, .46], [81, .65], [78, .80], [69, .86], [54, .81]];
    for(i=[0:len(path)-2]) hull() for(j=[i,i+1])
        translate([path[j][0],0,seat_z+cup_h*path[j][1]]) sphere(r=3.5,$fn=20);
}
'''


def replace_one(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f'找不到唯一的原始定义：{old}')
    return source.replace(old, new)


def programs(case, source):
    defs, sep, assembly = source.partition('// ===== assembly =====')
    if not sep:
        raise ValueError('缺少装配段')
    defs += '\nmodule original() {\n' + assembly + '\n}\n'
    pose = 'rotate([0,0,45]) original();'
    if case == 'dome':
        shell = 'original(); translate([0,0,-1]) scale([.96,.96,.98]) original();'
        single = defs + 'difference(){' + shell + '}'
        joint = defs + 'difference(){' + shell + ' translate([-15,26,-2]) cube([30,40,29]);}'
    elif case == 'sphere':
        single = replace_one(defs, 'for (s=[-1,1]) {',
                             'for(a=[0,180]) rotate([0,0,a]) for (s=[-1,1]) {') + 'original();'
        joint = replace_one(single, 'shell_wall = 2.5;', 'shell_wall = 1.5;')
    elif case == 'cup':
        single = defs + EAR + 'union(){ original(); ear(); }'
        joint = replace_one(single, 'cup_h = cup_mouth_d*0.69;', 'cup_h = cup_mouth_d*.78;')
    elif case == 'tower':
        stretch = 'scale([1.46,1.46,1]) original();'
        single = defs + stretch
        joint = defs + 'rotate([0,0,45]) ' + stretch
    else:
        raise ValueError(case)
    return dict(base=source, pose=defs+pose, single=single, joint=joint,
                negative=defs+'scale([1,1,.55]) original();')


def build(work, openscad):
    for case, uid in CASES.items():
        source = (ARCHIVE / uid / 'work/procedura/outputs/mcp/bench_case/final.scad').read_text()
        out = work / case
        out.mkdir(parents=True, exist_ok=True)
        for name, program in programs(case, source).items():
            scad = out / (name + '.scad')
            scad.write_text(program)
            print(case, name, flush=True)
            subprocess.run([openscad, '--backend=Manifold', '--export-format=binstl',
                            '-o', scad.with_suffix('.stl'), scad], check=True, timeout=180)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, default=WORK)
    parser.add_argument('--openscad', type=Path, default=ROOT / '.procedura/prefix/openscad')
    args = parser.parse_args()
    build(args.work, args.openscad)
