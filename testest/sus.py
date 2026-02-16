import multiprocessing, multiprocessing.dummy, time
def do_stuff(a):
    print(a, __name__)

def do_stuff_threads(x =  [1,2,3,4,5]):
    time.sleep(1)
    with multiprocessing.dummy.Pool(2) as p:
        time.sleep(1)
        p.map(do_stuff, x)