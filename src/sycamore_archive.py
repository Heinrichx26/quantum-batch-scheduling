"""Read literal graph and shot records of Figshare 12597590.v2.

Inspect protocol-4 tokens as data. Never import classes, invoke constructors,
or execute any functions described in the downloaded archive.
"""
from pickletools import genops
from sycamore_source import FOLDER,FILES,digest


class Record:
    def __init__(self,name):
        self.name = name
        self.state = None


def fields(stream,rows):
    values = []
    memo = []
    marks = []
    for op,arg,_ in genops(stream):
        code = op.name
        if code in ('PROTO','FRAME'):
            continue
        if code=='MARK':
            marks.append(len(values))
        elif code=='MEMOIZE':
            memo.append(values[-1])
        elif code in ('BINGET','LONG_BINGET'):
            values.append(memo[arg])
        elif code=='EMPTY_LIST':
            values.append([])
        elif code=='EMPTY_TUPLE':
            values.append(())
        elif code=='EMPTY_DICT':
            values.append({})
        elif code in ('NONE','NEWFALSE','NEWTRUE','BININT1','BININT2','BININT','BINFLOAT',
                      'SHORT_BINUNICODE','SHORT_BINBYTES','BINBYTES'):
            values.append(arg)
        elif code in ('APPENDS','SETITEMS','TUPLE'):
            start = marks.pop()
            items = values[start:]
            del values[start:]
            if code=='APPENDS':
                values[-1].extend(items)
            elif code=='SETITEMS':
                values[-1].update(zip(items[::2],items[1::2]))
            else:
                values.append(tuple(items))
        elif code=='APPEND':
            item = values.pop()
            values[-1].append(item)
        elif code=='SETITEM':
            item = values.pop()
            key = values.pop()
            values[-1][key] = item
        elif code in ('TUPLE1','TUPLE2','TUPLE3'):
            n = int(code[-1])
            values[-n:] = [tuple(values[-n:])]
        elif code=='STACK_GLOBAL':
            values[-2:] = ['.'.join(values[-2:])]
        elif code in ('NEWOBJ','REDUCE'):
            values[-2:] = [Record(values[-2])]
        elif code=='BUILD':
            state = values.pop()
            values[-1].state = state
            if isinstance(state,tuple) and len(state)==5 and isinstance(state[4],list) and len(state[4])>=8*rows:
                assert state[1]==(8,rows) and len(state[4])==8*rows
                return [state[4][i:i+rows] for i in range(0,len(state[4]),rows)]
        else:
            raise ValueError(code)
    raise ValueError('Missing records')


def read_data(rows):
    path = FOLDER/FILES[-1][0]
    if digest(path)!=FILES[-1][3]:
        raise ValueError('Figshare checksum mismatch')
    with path.open('rb') as stream:
        return fields(stream,rows)
