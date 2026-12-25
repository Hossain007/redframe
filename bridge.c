// CPython dispatch only. The numeric operations and the final reduction run in Blood.
#define PY_SSIZE_T_CLEAN
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <Python.h>
#include <numpy/arrayobject.h>
#include <pthread.h>
#include <unistd.h>
#include "rf.h"
#define LIMIT 32
enum Kind { REDUCE, MAP, BINARY, PACK };
typedef struct {
    enum Kind kind;
    int op, width, error[LIMIT];
    size_t n, offsets[LIMIT+1];
    double scalar, stats[LIMIT*2], *input[3], *output[3];
    uint8_t *mask;
    uint64_t *positions;
} Task;

static void execute(Task *t, int id) {
    size_t start=t->n*id/t->width, n=t->n*(id+1)/t->width-start;
    double *a=t->input[0]+start;
    switch(t->kind) {
        case REDUCE:
            rf_partial(a,n,t->stats+2*id,2);
            break;
        case MAP:
            rf_map(a,n,t->output[0]+start,n,t->op,t->scalar);
            break;
        case BINARY:
            rf_binary(a,n,t->input[1]+start,n,t->output[0]+start,n,t->op);
            break;
        case PACK: {
            size_t k=t->offsets[id], m=t->offsets[id+1]-k;
            if(!m) return;
            uint64_t done=rf_compact_three(t->mask+start,n,t->positions+k,m,
                a,n,t->input[1]+start,n,t->input[2]+start,n,
                t->output[0]+k,m,t->output[1]+k,m,t->output[2]+k,m,start);
            if(done!=m){t->error[id]=-1;return;}
            break;
        }
    }
    t->error[id]=blood_last_trap_code();
}

// Sleeping workers. Submitters serialize dispatch, with the caller doing slice zero.
// After fork the child uses serial dispatch and never touches inherited locks.
static pthread_mutex_t submit=PTHREAD_MUTEX_INITIALIZER, lock=PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t begin[LIMIT], done=PTHREAD_COND_INITIALIZER;
static pthread_t threads[LIMIT];
static int started, remaining, stopping;
static pid_t owner;
static unsigned long generation, initial[LIMIT];
static Task *current;
static void *worker(void *arg) {
    int id=(int)(intptr_t)arg;
    pthread_mutex_lock(&lock);
    unsigned long seen=initial[id];
    for(;;) {
        while(!stopping && seen==generation) pthread_cond_wait(&begin[id],&lock);
        if(stopping) break;
        seen=generation;
        Task *t=current;
        if(!t || id>=t->width) continue;
        pthread_mutex_unlock(&lock);
        execute(t,id);
        pthread_mutex_lock(&lock);
        if(--remaining==0) pthread_cond_signal(&done);
    }
    pthread_mutex_unlock(&lock);
    return NULL;
}
static void dispatch(Task *t) {
    if(t->width==1 || getpid()!=owner) {
        for(int i=0;i<t->width;i++) execute(t,i);
        return;
    }
    pthread_mutex_lock(&submit);
    pthread_mutex_lock(&lock);
    // Launch new workers with a guaranteed first job even if they start late.

    while(started<t->width-1) {
        initial[started+1]=generation;
        pthread_cond_init(&begin[started+1],NULL);
        if(pthread_create(&threads[started],NULL,worker,(void*)(intptr_t)(started+1))) { pthread_cond_destroy(&begin[started+1]);break; }
        started++;
    }
    current=t;
    remaining=started<t->width-1?started:t->width-1;
    generation++;
    for(int i=1;i<=remaining;i++) pthread_cond_signal(&begin[i]);
    pthread_mutex_unlock(&lock);
    execute(t,0);
    for(int i=started+1;i<t->width;i++) execute(t,i);
    pthread_mutex_lock(&lock);
    while(remaining) pthread_cond_wait(&done,&lock);
    current=NULL;
    pthread_mutex_unlock(&lock);
    pthread_mutex_unlock(&submit);
}
// Reuse released storage only. A capsule owns each live buffer until the
// last ndarray view is gone. All pool bookkeeping runs under the GIL.
#define SLOTS 16
#define MAX_SPARE (128u*1024u*1024u)
typedef struct {void *data;size_t bytes;} Block;
static Block spare[SLOTS];
static size_t retained;
static void release_block(PyObject *capsule) {
    Block *b=PyCapsule_GetPointer(capsule,"redframe.storage");
    if(!b) {PyErr_Clear();return;}
    if(!stopping && b->bytes<=MAX_SPARE-retained) {
        for(int i=0;i<SLOTS;i++) if(!spare[i].data) {
            spare[i]=*b;
            retained+=b->bytes;
            b->data=NULL;
            break;
        }
    }
    free(b->data);
    free(b);
}
static PyObject *new_column(npy_intp n,int dtype) {
    if(n<32768 || n>MAX_SPARE/8) return PyArray_SimpleNew(1,&n,dtype);
    size_t bytes=((size_t)n*8+65535)&~(size_t)65535;
    Block *b=malloc(sizeof(*b));
    if(!b) return PyErr_NoMemory();
    *b=(Block){NULL,bytes};
    int best=-1;
    for(int i=0;i<SLOTS;i++) if(spare[i].data && spare[i].bytes>=bytes &&
        spare[i].bytes<=2*bytes && (best<0 || spare[i].bytes<spare[best].bytes)) best=i;
    if(best>=0) {
        *b=spare[best];
        retained-=b->bytes;
        spare[best]=(Block){0};
    } else if(posix_memalign(&b->data,64,bytes)) {
        free(b);return PyErr_NoMemory();
    }
    PyObject *owner_obj=PyCapsule_New(b,"redframe.storage",release_block);
    if(!owner_obj) { free(b->data);free(b);return NULL; }
    PyObject *out=PyArray_SimpleNewFromData(1,&n,dtype,b->data);
    if(!out) { Py_DECREF(owner_obj);return NULL; }
    if(PyArray_SetBaseObject((PyArrayObject*)out,owner_obj)<0) {Py_DECREF(out);return NULL;}
    return out;
}

static void shutdown_pool(void *module) {
    if(getpid()!=owner) return;
    pthread_mutex_lock(&lock);
    stopping=1;
    for(int i=0;i<SLOTS;i++) free(spare[i].data);
    for(int i=1;i<=started;i++) pthread_cond_signal(&begin[i]);
    pthread_mutex_unlock(&lock);
    for(int i=0;i<started;i++) pthread_join(threads[i],NULL);
}
static int run(Task *t) {
    Py_BEGIN_ALLOW_THREADS
    dispatch(t);
    Py_END_ALLOW_THREADS
    for(int i=0;i<t->width;i++) {
        if(t->error[i]) { PyErr_Format(PyExc_RuntimeError,"Blood slice error %d",t->error[i]);return -1; }
    }
    return 0;
}
static int vector(PyObject *x,int type) {
    return PyArray_CheckExact(x) && PyArray_NDIM((PyArrayObject*)x)==1 &&
        PyArray_TYPE((PyArrayObject*)x)==type && PyArray_ISCARRAY_RO((PyArrayObject*)x);
}
static PyObject *invalid(void) {
    PyErr_SetString(PyExc_ValueError,"Invalid native dispatch arguments");
    return NULL;
}
#define DATA(x) PyArray_DATA((PyArrayObject*)(x))
#define SIZE(x) PyArray_DIM((PyArrayObject*)(x),0)
static PyObject *reduce_values(PyObject *self,PyObject *const *args,Py_ssize_t argc) {
    if(argc!=3 || !vector(args[0],NPY_DOUBLE)) return invalid();
    long op=PyLong_AsLong(args[1]), width=PyLong_AsLong(args[2]);
    if(width<1 || width>LIMIT || op<0 || op>6) return invalid();
    npy_intp n=SIZE(args[0]);
    double *a=DATA(args[0]), result;
    if(n<2097152 && width>3) width=3;
    if(width==1 || n<262144 || (op!=0 && op!=2)) {
        if(n<65536) result=rf_reduce(a,n,op);
        else {
            Py_BEGIN_ALLOW_THREADS
            result=rf_reduce(a,n,op);
            Py_END_ALLOW_THREADS
        }
    } else {
        Task t={.kind=REDUCE,.width=width,.n=n,.input={a}};
        if(run(&t)) return NULL;
        result=rf_combine(t.stats,width*2,op);
    }
    if(blood_last_trap_code()) {PyErr_SetString(PyExc_RuntimeError,"Blood reduction failed");return NULL;}
    return PyFloat_FromDouble(result);
}
static PyObject *apply(PyObject *self,PyObject *const *args,Py_ssize_t argc) {
    if(argc!=4 || !vector(args[0],NPY_DOUBLE)) return invalid();
    long op=PyLong_AsLong(args[2]), width=PyLong_AsLong(args[3]);
    if(width<1 || width>LIMIT || op<0 || op>4) return invalid();
    npy_intp n=SIZE(args[0]);
    Task t={.width=width,.n=n,.op=op,.input={DATA(args[0])}};
    if(PyFloat_Check(args[1])) { t.kind=MAP; t.scalar=PyFloat_AS_DOUBLE(args[1]); }
    else {
        if(!vector(args[1],NPY_DOUBLE) || SIZE(args[1])!=n || op>3) return invalid();
        t.kind=BINARY; t.input[1]=DATA(args[1]);
    }
    PyObject *out=new_column(n,NPY_DOUBLE);
    if(!out) return NULL;
    t.output[0]=DATA(out);
    if(run(&t)) {Py_DECREF(out);return NULL;}
    return out;
}
// Compact three contiguous columns and return source positions for any remaining columns.
static PyObject *pack(PyObject *self,PyObject *const *args,Py_ssize_t argc) {
    if(argc!=6 || !vector(args[0],NPY_UBYTE)) return invalid();
    long width=PyLong_AsLong(args[4]);
    if(width<1 || width>LIMIT) return invalid();
    npy_intp n=SIZE(args[0]);
    if(!PyTuple_CheckExact(args[5]) || PyTuple_GET_SIZE(args[5])!=width) return invalid();
    Task t={.kind=PACK,.width=width,.n=n,.mask=DATA(args[0])};
    for(int j=0;j<3;j++) {
        if(!vector(args[j+1],NPY_DOUBLE) || SIZE(args[j+1])!=n) return invalid();
        t.input[j]=DATA(args[j+1]);
    }
    for(int i=0;i<width;i++) {
        size_t start=t.n*i/width, count=t.n*(i+1)/width-start;
        size_t k=PyLong_AsSize_t(PyTuple_GET_ITEM(args[5],i));
        if(k>count || PyErr_Occurred()) return invalid();
        t.offsets[i+1]=t.offsets[i]+k;
    }
    npy_intp size=t.offsets[width];
    PyObject *out=PyTuple_New(4);
    if(!out) return NULL;
    for(int j=0;j<4;j++) {
        PyObject *part=new_column(size,j==3?NPY_UINT64:NPY_DOUBLE);
        if(!part) {Py_DECREF(out);return NULL;}
        PyTuple_SET_ITEM(out,j,part);
        if(j==3) t.positions=DATA(part);else t.output[j]=DATA(part);
    }
    if(size && run(&t)) {Py_DECREF(out);return NULL;}
    return out;
}
static PyMethodDef methods[]={
    {"pack",(PyCFunction)pack,METH_FASTCALL,NULL},
    {"reduce",(PyCFunction)reduce_values,METH_FASTCALL,NULL},
    {"apply",(PyCFunction)apply,METH_FASTCALL,NULL},
    {NULL,NULL,0,NULL}
};
static struct PyModuleDef module={PyModuleDef_HEAD_INIT,"_rfbridge",NULL,-1,methods,NULL,NULL,NULL,shutdown_pool};
PyMODINIT_FUNC PyInit__rfbridge(void) {
    import_array();
    owner=getpid();
    return PyModule_Create(&module);
}
