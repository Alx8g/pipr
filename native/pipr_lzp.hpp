// Fast LZP/NCTR codec used by pipr fast backend.
// Includes symmetric block encoding and decoding, reversible transforms, RLE
// handling, PPMd integration, threading, and fallback storage.


#include <cstdint>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <string>
#include <thread>
#include <memory>
#include <unordered_map>
#include <cmath>
#include <array>
#include <numeric>
#include <string_view>
#include "nctr_deflate.hpp"
#include "nctr_codec.hpp"
#include "pipr_bwt.hpp"
#include "pipr_qrecord.hpp"
#include "pipr_raster2d.hpp"
#include "pipr_varrec.hpp"
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#define LZPFINAL_HAVE_NEON 1
#else
#define LZPFINAL_HAVE_NEON 0
#endif

namespace pipr_lzp {

typedef uint8_t Byte;
typedef uint16_t UInt16;
typedef uint32_t UInt32;
typedef int32_t Int32;
typedef int BoolInt;
#ifndef True
#define True 1
#define False 0
#endif
#define EXTERN_C_BEGIN
#define EXTERN_C_END
#define Z7_FORCE_INLINE __attribute__((always_inline)) inline
#define Z7_NO_INLINE __attribute__((noinline))
#define MY_ALIGN(x) alignas(x)
#define MY_CPU_pragma_pack_push_1 _Pragma("pack(push, 1)")
#define MY_CPU_pragma_pop _Pragma("pack(pop)")

struct IByteIn_;
typedef const IByteIn_ *IByteInPtr;
struct IByteIn_ { Byte (*Read)(IByteInPtr p); };
#define IByteIn_Read(p) (p)->Read(p)
struct IByteOut_;
typedef const IByteOut_ *IByteOutPtr;
struct IByteOut_ { void (*Write)(IByteOutPtr p, Byte b); };
#define IByteOut_Write(p,b) (p)->Write(p,b)
struct ISzAlloc;
typedef const ISzAlloc *ISzAllocPtr;
struct ISzAlloc {
  void *(*Alloc)(ISzAllocPtr p, size_t size);
  void (*Free)(ISzAllocPtr p, void *address);
};
#define ISzAlloc_Alloc(p,size) (p)->Alloc(p,size)
#define ISzAlloc_Free(p,a) (p)->Free(p,a)
/* Ppmd.h -- PPMD codec common code
2023-03-05 : Igor Pavlov : Public domain
This code is based on PPMd var.H (2001): Dmitry Shkarin : Public domain */

#ifndef ZIP7_INC_PPMD_H
#define ZIP7_INC_PPMD_H


EXTERN_C_BEGIN

#if defined(MY_CPU_SIZEOF_POINTER) && (MY_CPU_SIZEOF_POINTER == 4)
/*
   PPMD code always uses 32-bit internal fields in PPMD structures to store internal references in main block.
   if (PPMD_32BIT is     defined), the PPMD code stores internal pointers to 32-bit reference fields.
   if (PPMD_32BIT is NOT defined), the PPMD code stores internal UInt32 offsets to reference fields.
   if (pointer size is 64-bit), then (PPMD_32BIT) mode is not allowed,
   if (pointer size is 32-bit), then (PPMD_32BIT) mode is optional,
     and it's allowed to disable PPMD_32BIT mode even if pointer is 32-bit.
   PPMD code works slightly faster in (PPMD_32BIT) mode.
*/
  #define PPMD_32BIT
#endif

#define PPMD_INT_BITS 7
#define PPMD_PERIOD_BITS 7
#define PPMD_BIN_SCALE (1 << (PPMD_INT_BITS + PPMD_PERIOD_BITS))

#define PPMD_GET_MEAN_SPEC(summ, shift, round) (((summ) + (1 << ((shift) - (round)))) >> (shift))
#define PPMD_GET_MEAN(summ) PPMD_GET_MEAN_SPEC((summ), PPMD_PERIOD_BITS, 2)
#define PPMD_UPDATE_PROB_0(prob) ((prob) + (1 << PPMD_INT_BITS) - PPMD_GET_MEAN(prob))
#define PPMD_UPDATE_PROB_1(prob) ((prob) - PPMD_GET_MEAN(prob))

#define PPMD_N1 4
#define PPMD_N2 4
#define PPMD_N3 4
#define PPMD_N4 ((128 + 3 - 1 * PPMD_N1 - 2 * PPMD_N2 - 3 * PPMD_N3) / 4)
#define PPMD_NUM_INDEXES (PPMD_N1 + PPMD_N2 + PPMD_N3 + PPMD_N4)

MY_CPU_pragma_pack_push_1
/* Most compilers works OK here even without #pragma pack(push, 1), but some GCC compilers need it. */

/* SEE-contexts for PPM-contexts with masked symbols */
typedef struct
{
  UInt16 Summ; /* Freq */
  Byte Shift;  /* Speed of Freq change; low Shift is for fast change */
  Byte Count;  /* Count to next change of Shift */
} CPpmd_See;

#define Ppmd_See_UPDATE(p) \
  { if ((p)->Shift < PPMD_PERIOD_BITS && --(p)->Count == 0) \
    { (p)->Summ = (UInt16)((p)->Summ << 1); \
      (p)->Count = (Byte)(3 << (p)->Shift++); }}


typedef struct
{
  Byte Symbol;
  Byte Freq;
  UInt16 Successor_0;
  UInt16 Successor_1;
} CPpmd_State;

typedef struct CPpmd_State2_
{
  Byte Symbol;
  Byte Freq;
} CPpmd_State2;

typedef struct CPpmd_State4_
{
  UInt16 Successor_0;
  UInt16 Successor_1;
} CPpmd_State4;

MY_CPU_pragma_pop

/*
   PPMD code can write full CPpmd_State structure data to CPpmd*_Context
      at (byte offset = 2) instead of some fields of original CPpmd*_Context structure.
   
   If we use pointers to different types, but that point to shared
   memory space, we can have aliasing problem (strict aliasing).
   
   XLC compiler in -O2 mode can change the order of memory write instructions
   in relation to read instructions, if we have use pointers to different types.
   
   To solve that aliasing problem we use combined CPpmd*_Context structure
   with unions that contain the fields from both structures:
   the original CPpmd*_Context and CPpmd_State.
   So we can access the fields from both structures via one pointer,
   and the compiler doesn't change the order of write instructions
   in relation to read instructions.

   If we don't use memory write instructions to shared memory in
   some local code, and we use only reading instructions (read only),
   then probably it's safe to use pointers to different types for reading.
*/
  


#ifdef PPMD_32BIT

  #define Ppmd_Ref_Type(type)   type *
  #define Ppmd_GetRef(p, ptr)   (ptr)
  #define Ppmd_GetPtr(p, ptr)   (ptr)
  #define Ppmd_GetPtr_Type(p, ptr, note_type) (ptr)

#else

  #define Ppmd_Ref_Type(type)   UInt32
  #define Ppmd_GetRef(p, ptr)   ((UInt32)((Byte *)(ptr) - (p)->Base))
  #define Ppmd_GetPtr(p, offs)  ((void *)((p)->Base + (offs)))
  #define Ppmd_GetPtr_Type(p, offs, type) ((type *)Ppmd_GetPtr(p, offs))

#endif // PPMD_32BIT


typedef Ppmd_Ref_Type(CPpmd_State) CPpmd_State_Ref;
typedef Ppmd_Ref_Type(void)        CPpmd_Void_Ref;
typedef Ppmd_Ref_Type(Byte)        CPpmd_Byte_Ref;


/*
#ifdef MY_CPU_LE_UNALIGN
// the unaligned 32-bit access latency can be too large, if the data is not in L1 cache.
#define Ppmd_GET_SUCCESSOR(p) ((CPpmd_Void_Ref)*(const UInt32 *)(const void *)&(p)->Successor_0)
#define Ppmd_SET_SUCCESSOR(p, v) *(UInt32 *)(void *)(void *)&(p)->Successor_0 = (UInt32)(v)

#else
*/

/*
   We can write 16-bit halves to 32-bit (Successor) field in any selected order.
   But the native order is more consistent way.
   So we use the native order, if LE/BE order can be detected here at compile time.
*/

#ifdef MY_CPU_BE

  #define Ppmd_GET_SUCCESSOR(p) \
    ( (CPpmd_Void_Ref) (((UInt32)(p)->Successor_0 << 16) | (p)->Successor_1) )

  #define Ppmd_SET_SUCCESSOR(p, v) { \
    (p)->Successor_0 = (UInt16)(((UInt32)(v) >> 16) /* & 0xFFFF */); \
    (p)->Successor_1 = (UInt16)((UInt32)(v) /* & 0xFFFF */); }

#else

  Z7_FORCE_INLINE static UInt32 Ppmd_LoadSuccessor32(const CPpmd_State *s) {
    UInt32 v;
    memcpy(&v, &s->Successor_0, sizeof(v));
    return v;
  }
  Z7_FORCE_INLINE static void Ppmd_StoreSuccessor32(CPpmd_State *s, UInt32 v) {
    memcpy(&s->Successor_0, &v, sizeof(v));
  }

  #define Ppmd_GET_SUCCESSOR(p) \
    ( (CPpmd_Void_Ref) Ppmd_LoadSuccessor32(p) )

  #define Ppmd_SET_SUCCESSOR(p, v) { \
    Ppmd_StoreSuccessor32((p), (UInt32)(v)); }

#endif

// #endif


#define PPMD_SetAllBitsIn256Bytes(p) \
  { size_t z; for (z = 0; z < 256 / sizeof(p[0]); z += 8) { \
  p[z+7] = p[z+6] = p[z+5] = p[z+4] = p[z+3] = p[z+2] = p[z+1] = p[z+0] = ~(size_t)0; }}

EXTERN_C_END
 
#endif
/* Ppmd8.h -- Ppmd8 (PPMdI) compression codec
2023-04-02 : Igor Pavlov : Public domain
This code is based on:
  PPMd var.I (2002): Dmitry Shkarin : Public domain
  Carryless rangecoder (1999): Dmitry Subbotin : Public domain */

#ifndef ZIP7_INC_PPMD8_H
#define ZIP7_INC_PPMD8_H


EXTERN_C_BEGIN

#define PPMD8_MIN_ORDER 2
#define PPMD8_MAX_ORDER 17




struct CPpmd8_Context_;

typedef Ppmd_Ref_Type(struct CPpmd8_Context_) CPpmd8_Context_Ref;

// MY_CPU_pragma_pack_push_1

typedef struct CPpmd8_Context_
{
  Byte NumStats;
  Byte Flags;
  
  union
  {
    UInt16 SummFreq;
    CPpmd_State2 State2;
  } Union2;
  
  union
  {
    CPpmd_State_Ref Stats;
    CPpmd_State4 State4;
  } Union4;

  CPpmd8_Context_Ref Suffix;
} CPpmd8_Context;

// MY_CPU_pragma_pop

#define Ppmd8Context_OneState(p) ((CPpmd_State *)&(p)->Union2)

/* PPMdI code rev.2 contains the fix over PPMdI code rev.1.
   But the code PPMdI.2 is not compatible with PPMdI.1 for some files compressed
   in FREEZE mode. So we disable FREEZE mode support. */

// #define PPMD8_FREEZE_SUPPORT

enum
{
  PPMD8_RESTORE_METHOD_RESTART,
  PPMD8_RESTORE_METHOD_CUT_OFF
  #ifdef PPMD8_FREEZE_SUPPORT
  , PPMD8_RESTORE_METHOD_FREEZE
  #endif
  , PPMD8_RESTORE_METHOD_UNSUPPPORTED
};








typedef struct
{
  CPpmd8_Context *MinContext, *MaxContext;
  CPpmd_State *FoundState;
  unsigned OrderFall, InitEsc, PrevSuccess, MaxOrder, RestoreMethod;
  Int32 RunLength, InitRL; /* must be 32-bit at least */

  UInt32 Size;
  UInt32 GlueCount;
  UInt32 AlignOffset;
  Byte *Base, *LoUnit, *HiUnit, *Text, *UnitsStart;

  UInt32 Range;
  UInt32 Code;
  UInt32 Low;
  union
  {
    IByteInPtr In;
    IByteOutPtr Out;
  } Stream;

  Byte Indx2Units[PPMD_NUM_INDEXES + 2]; // +2 for alignment
  Byte Units2Indx[128];
  CPpmd_Void_Ref FreeList[PPMD_NUM_INDEXES];
  UInt32 Stamps[PPMD_NUM_INDEXES];
  Byte NS2BSIndx[256], NS2Indx[260];
  Byte ExpEscape[16];
  CPpmd_See DummySee, See[24][32];
  UInt16 BinSumm[25][64];
  UInt32 MaskTag[256];
  UInt32 MaskGeneration;

} CPpmd8;


void Ppmd8_Construct(CPpmd8 *p);
BoolInt Ppmd8_Alloc(CPpmd8 *p, UInt32 size, ISzAllocPtr alloc);
void Ppmd8_Free(CPpmd8 *p, ISzAllocPtr alloc);
void Ppmd8_Init(CPpmd8 *p, unsigned maxOrder, unsigned restoreMethod);
#define Ppmd8_WasAllocated(p) ((p)->Base != NULL)


/* ---------- Internal Functions ---------- */

#define Ppmd8_GetPtr(p, ptr)     Ppmd_GetPtr(p, ptr)
#define Ppmd8_GetContext(p, ptr) Ppmd_GetPtr_Type(p, ptr, CPpmd8_Context)
#define Ppmd8_GetStats(p, ctx)   Ppmd_GetPtr_Type(p, (ctx)->Union4.Stats, CPpmd_State)

Z7_FORCE_INLINE static void Ppmd8_Update1(CPpmd8 *p);
Z7_FORCE_INLINE static void Ppmd8_Update1_0(CPpmd8 *p);
Z7_FORCE_INLINE static void Ppmd8_Update2(CPpmd8 *p);






#define Ppmd8_GetBinSumm(p) \
    &p->BinSumm[p->NS2Indx[(size_t)Ppmd8Context_OneState(p->MinContext)->Freq - 1]] \
    [ p->PrevSuccess + ((p->RunLength >> 26) & 0x20) \
    + p->NS2BSIndx[Ppmd8_GetContext(p, p->MinContext->Suffix)->NumStats] + \
    + p->MinContext->Flags ]


Z7_FORCE_INLINE static CPpmd_See *Ppmd8_MakeEscFreq(CPpmd8 *p, unsigned numMasked, UInt32 *scale);


/* 20.01: the original PPMdI encoder and decoder probably could work incorrectly in some rare cases,
   where the original PPMdI code can give "Divide by Zero" operation.
   We use the following fix to allow correct working of encoder and decoder in any cases.
   We correct (Escape_Freq) and (_sum_), if (_sum_) is larger than p->Range) */
#define PPMD8_CORRECT_SUM_RANGE(p, _sum_) if (_sum_ > p->Range /* /1 */) _sum_ = p->Range;


/* ---------- Decode ---------- */

#define PPMD8_SYM_END    (-1)
#define PPMD8_SYM_ERROR  (-2)

/*
You must set (CPpmd8::Stream.In) before Ppmd8_RangeDec_Init()

Ppmd8_DecodeSymbol()
out:
  >= 0 : decoded byte
    -1 : PPMD8_SYM_END   : End of payload marker
    -2 : PPMD8_SYM_ERROR : Data error
*/


BoolInt Ppmd8_Init_RangeDec(CPpmd8 *p);
#define Ppmd8_RangeDec_IsFinishedOK(p) ((p)->Code == 0)
int Ppmd8_DecodeSymbol(CPpmd8 *__restrict p);








/* ---------- Encode ---------- */

#define Ppmd8_Init_RangeEnc(p) { (p)->Low = 0; (p)->Range = 0xFFFFFFFF; }
void Ppmd8_Flush_RangeEnc(CPpmd8 *p);
void Ppmd8_EncodeSymbol(CPpmd8 *__restrict p, int symbol);


EXTERN_C_END
 
#endif
/* Ppmd8.c -- PPMdI codec
2023-09-07 : Igor Pavlov : Public domain
This code is based on PPMd var.I (2002): Dmitry Shkarin : Public domain */







MY_ALIGN(16)
static const Byte PPMD8_kExpEscape[16] = { 25, 14, 9, 7, 5, 5, 4, 4, 4, 3, 3, 3, 2, 2, 2, 2 };
MY_ALIGN(16)
static const UInt16 PPMD8_kInitBinEsc[] = { 0x3CDD, 0x1F3F, 0x59BF, 0x48F3, 0x64A1, 0x5ABC, 0x6632, 0x6051};

#define MAX_FREQ 80
#define UNIT_SIZE 12

#define U2B(nu) ((UInt32)(nu) * UNIT_SIZE)
#define U2I(nu) (p->Units2Indx[(size_t)(nu) - 1])
#define I2U(indx) ((unsigned)p->Indx2Units[indx])


#define REF(ptr) Ppmd_GetRef(p, ptr)

#define STATS_REF(ptr) ((CPpmd_State_Ref)REF(ptr))

#define CTX(ref) ((CPpmd8_Context *)Ppmd8_GetContext(p, ref))
#define STATS(ctx) Ppmd8_GetStats(p, ctx)
#define ONE_STATE(ctx) Ppmd8Context_OneState(ctx)
#define SUFFIX(ctx) CTX((ctx)->Suffix)

Z7_FORCE_INLINE static UInt32 Ppmd8_REFB(const Byte *base, const void *ptr) {
  return (UInt32)((const Byte *)ptr - base);
}
Z7_FORCE_INLINE static CPpmd8_Context *Ppmd8_CTXB(Byte *base, CPpmd8_Context_Ref ref) {
  return (CPpmd8_Context *)(void *)(base + ref);
}
Z7_FORCE_INLINE static CPpmd_State *Ppmd8_STATSB(Byte *base, CPpmd8_Context *ctx) {
  return (CPpmd_State *)(void *)(base + ctx->Union4.Stats);
}

typedef CPpmd8_Context * PPMD8_CTX_PTR;

struct CPpmd8_Node_;

typedef Ppmd_Ref_Type(struct CPpmd8_Node_) CPpmd8_Node_Ref;

typedef struct CPpmd8_Node_
{
  UInt32 Stamp;
  
  CPpmd8_Node_Ref Next;
  UInt32 NU;
} CPpmd8_Node;

#define NODE(r)  Ppmd_GetPtr_Type(p, r, CPpmd8_Node)

void Ppmd8_Construct(CPpmd8 *p)
{
  unsigned i, k, m;

  p->Base = NULL;

  for (i = 0, k = 0; i < PPMD_NUM_INDEXES; i++)
  {
    unsigned step = (i >= 12 ? 4 : (i >> 2) + 1);
    do { p->Units2Indx[k++] = (Byte)i; } while (--step);
    p->Indx2Units[i] = (Byte)k;
  }

  p->NS2BSIndx[0] = (0 << 1);
  p->NS2BSIndx[1] = (1 << 1);
  memset(p->NS2BSIndx + 2, (2 << 1), 9);
  memset(p->NS2BSIndx + 11, (3 << 1), 256 - 11);

  for (i = 0; i < 5; i++)
    p->NS2Indx[i] = (Byte)i;
  
  for (m = i, k = 1; i < 260; i++)
  {
    p->NS2Indx[i] = (Byte)m;
    if (--k == 0)
      k = (++m) - 4;
  }

  memcpy(p->ExpEscape, PPMD8_kExpEscape, 16);
  memset(p->MaskTag, 0, sizeof(p->MaskTag));
  p->MaskGeneration = 0;
}


void Ppmd8_Free(CPpmd8 *p, ISzAllocPtr alloc)
{
  ISzAlloc_Free(alloc, p->Base);
  p->Size = 0;
  p->Base = NULL;
}


BoolInt Ppmd8_Alloc(CPpmd8 *p, UInt32 size, ISzAllocPtr alloc)
{
  if (!p->Base || p->Size != size)
  {
    Ppmd8_Free(p, alloc);
    p->AlignOffset = (4 - size) & 3;
    if ((p->Base = (Byte *)ISzAlloc_Alloc(alloc, p->AlignOffset + size)) == NULL)
      return False;
    p->Size = size;
  }
  return True;
}



// ---------- Internal Memory Allocator ----------






#define EMPTY_NODE 0xFFFFFFFF


static void Ppmd8_InsertNode(CPpmd8 *p, void *node, unsigned indx)
{
  ((CPpmd8_Node *)node)->Stamp = EMPTY_NODE;
  ((CPpmd8_Node *)node)->Next = (CPpmd8_Node_Ref)p->FreeList[indx];
  ((CPpmd8_Node *)node)->NU = I2U(indx);
  p->FreeList[indx] = REF(node);
  p->Stamps[indx]++;
}


static void *Ppmd8_RemoveNode(CPpmd8 *p, unsigned indx)
{
  CPpmd8_Node *node = NODE((CPpmd8_Node_Ref)p->FreeList[indx]);
  p->FreeList[indx] = node->Next;
  p->Stamps[indx]--;

  return node;
}


static void Ppmd8_SplitBlock(CPpmd8 *p, void *ptr, unsigned oldIndx, unsigned newIndx)
{
  unsigned i, nu = I2U(oldIndx) - I2U(newIndx);
  ptr = (Byte *)ptr + U2B(I2U(newIndx));
  if (I2U(i = U2I(nu)) != nu)
  {
    unsigned k = I2U(--i);
    Ppmd8_InsertNode(p, ((Byte *)ptr) + U2B(k), nu - k - 1);
  }
  Ppmd8_InsertNode(p, ptr, i);
}














static void Ppmd8_GlueFreeBlocks(CPpmd8 *p)
{
  /*
  we use first UInt32 field of 12-bytes UNITs as record type stamp
    CPpmd_State    { Byte Symbol; Byte Freq; : Freq != 0xFF
    CPpmd8_Context { Byte NumStats; Byte Flags; UInt16 SummFreq;  : Flags != 0xFF ???
    CPpmd8_Node    { UInt32 Stamp            : Stamp == 0xFFFFFFFF for free record
                                             : Stamp == 0 for guard
    Last 12-bytes UNIT in array is always contains 12-bytes order-0 CPpmd8_Context record
  */
  CPpmd8_Node_Ref n;

  p->GlueCount = 1 << 13;
  memset(p->Stamps, 0, sizeof(p->Stamps));
  
  /* we set guard NODE at LoUnit */
  if (p->LoUnit != p->HiUnit)
    ((CPpmd8_Node *)(void *)p->LoUnit)->Stamp = 0;

  {
    /* Glue free blocks */
    CPpmd8_Node_Ref *prev = &n;
    unsigned i;
    for (i = 0; i < PPMD_NUM_INDEXES; i++)
    {

      CPpmd8_Node_Ref next = (CPpmd8_Node_Ref)p->FreeList[i];
      p->FreeList[i] = 0;
      while (next != 0)
      {
        CPpmd8_Node *node = NODE(next);
        UInt32 nu = node->NU;
        *prev = next;
        next = node->Next;
        if (nu != 0)
        {
          CPpmd8_Node *node2;
          prev = &(node->Next);
          while ((node2 = node + nu)->Stamp == EMPTY_NODE)
          {
            nu += node2->NU;
            node2->NU = 0;
            node->NU = nu;
          }
        }
      }
    }

    *prev = 0;
  }



  






  

  
  
  
  
  
  
  
  
  /* Fill lists of free blocks */
  while (n != 0)
  {
    CPpmd8_Node *node = NODE(n);
    UInt32 nu = node->NU;
    unsigned i;
    n = node->Next;
    if (nu == 0)
      continue;
    for (; nu > 128; nu -= 128, node += 128)
      Ppmd8_InsertNode(p, node, PPMD_NUM_INDEXES - 1);
    if (I2U(i = U2I(nu)) != nu)
    {
      unsigned k = I2U(--i);
      Ppmd8_InsertNode(p, node + k, (unsigned)nu - k - 1);
    }
    Ppmd8_InsertNode(p, node, i);
  }
}


Z7_NO_INLINE
static void *Ppmd8_AllocUnitsRare(CPpmd8 *p, unsigned indx)
{
  unsigned i;
  
  if (p->GlueCount == 0)
  {
    Ppmd8_GlueFreeBlocks(p);
    if (p->FreeList[indx] != 0)
      return Ppmd8_RemoveNode(p, indx);
  }
  
  i = indx;
  
  do
  {
    if (++i == PPMD_NUM_INDEXES)
    {
      UInt32 numBytes = U2B(I2U(indx));
      Byte *us = p->UnitsStart;
      p->GlueCount--;
      return ((UInt32)(us - p->Text) > numBytes) ? (p->UnitsStart = us - numBytes) : (NULL);
    }
  }
  while (p->FreeList[i] == 0);
  
  {
    void *block = Ppmd8_RemoveNode(p, i);
    Ppmd8_SplitBlock(p, block, i, indx);
    return block;
  }
}


static void *Ppmd8_AllocUnits(CPpmd8 *p, unsigned indx)
{
  if (p->FreeList[indx] != 0)
    return Ppmd8_RemoveNode(p, indx);
  {
    UInt32 numBytes = U2B(I2U(indx));
    Byte *lo = p->LoUnit;
    if ((UInt32)(p->HiUnit - lo) >= numBytes)
    {
      p->LoUnit = lo + numBytes;
      return lo;
    }
  }
  return Ppmd8_AllocUnitsRare(p, indx);
}


#define MEM_12_CPY(dest, src, num) \
  { UInt32 *d = (UInt32 *)(dest); \
    const UInt32 *z = (const UInt32 *)(src); \
    unsigned n = (num); \
    do { \
      d[0] = z[0]; \
      d[1] = z[1]; \
      d[2] = z[2]; \
      z += 3; \
      d += 3; \
    } while (--n); \
  }



static void *ShrinkUnits(CPpmd8 *p, void *oldPtr, unsigned oldNU, unsigned newNU)
{
  unsigned i0 = U2I(oldNU);
  unsigned i1 = U2I(newNU);
  if (i0 == i1)
    return oldPtr;
  if (p->FreeList[i1] != 0)
  {
    void *ptr = Ppmd8_RemoveNode(p, i1);
    MEM_12_CPY(ptr, oldPtr, newNU)
    Ppmd8_InsertNode(p, oldPtr, i0);
    return ptr;
  }
  Ppmd8_SplitBlock(p, oldPtr, i0, i1);
  return oldPtr;
}


static void FreeUnits(CPpmd8 *p, void *ptr, unsigned nu)
{
  Ppmd8_InsertNode(p, ptr, U2I(nu));
}


static void SpecialFreeUnit(CPpmd8 *p, void *ptr)
{
  if ((Byte *)ptr != p->UnitsStart)
    Ppmd8_InsertNode(p, ptr, 0);
  else
  {
    #ifdef PPMD8_FREEZE_SUPPORT
    *(UInt32 *)ptr = EMPTY_NODE; /* it's used for (Flags == 0xFF) check in RemoveBinContexts() */
    #endif
    p->UnitsStart += UNIT_SIZE;
  }
}


/*
static void *MoveUnitsUp(CPpmd8 *p, void *oldPtr, unsigned nu)
{
  unsigned indx = U2I(nu);
  void *ptr;
  if ((Byte *)oldPtr > p->UnitsStart + (1 << 14) || REF(oldPtr) > p->FreeList[indx])
    return oldPtr;
  ptr = Ppmd8_RemoveNode(p, indx);
  MEM_12_CPY(ptr, oldPtr, nu)
  if ((Byte *)oldPtr != p->UnitsStart)
    Ppmd8_InsertNode(p, oldPtr, indx);
  else
    p->UnitsStart += U2B(I2U(indx));
  return ptr;
}
*/

static void ExpandTextArea(CPpmd8 *p)
{
  UInt32 count[PPMD_NUM_INDEXES];
  unsigned i;
 
  memset(count, 0, sizeof(count));
  if (p->LoUnit != p->HiUnit)
    ((CPpmd8_Node *)(void *)p->LoUnit)->Stamp = 0;
  
  {
    CPpmd8_Node *node = (CPpmd8_Node *)(void *)p->UnitsStart;
    while (node->Stamp == EMPTY_NODE)
    {
      UInt32 nu = node->NU;
      node->Stamp = 0;
      count[U2I(nu)]++;
      node += nu;
    }
    p->UnitsStart = (Byte *)node;
  }
  
  for (i = 0; i < PPMD_NUM_INDEXES; i++)
  {
    UInt32 cnt = count[i];
    if (cnt == 0)
      continue;
    {
      CPpmd8_Node_Ref *prev = (CPpmd8_Node_Ref *)&p->FreeList[i];
      CPpmd8_Node_Ref n = *prev;
      p->Stamps[i] -= cnt;
      for (;;)
      {
        CPpmd8_Node *node = NODE(n);
        n = node->Next;
        if (node->Stamp != 0)
        {
          prev = &node->Next;
          continue;
        }
        *prev = n;
        if (--cnt == 0)
          break;
      }
    }
  }
}


#define SUCCESSOR(p) Ppmd_GET_SUCCESSOR(p)
static void Ppmd8State_SetSuccessor(CPpmd_State *p, CPpmd_Void_Ref v)
{
  Ppmd_SET_SUCCESSOR(p, v)
}

#define RESET_TEXT(offs) { p->Text = p->Base + p->AlignOffset + (offs); }

Z7_NO_INLINE
static
void Ppmd8_RestartModel(CPpmd8 *p)
{
  unsigned i, k, m;

  memset(p->FreeList, 0, sizeof(p->FreeList));
  memset(p->Stamps, 0, sizeof(p->Stamps));
  RESET_TEXT(0)
  p->HiUnit = p->Text + p->Size;
  p->LoUnit = p->UnitsStart = p->HiUnit - p->Size / 8 / UNIT_SIZE * 7 * UNIT_SIZE;
  p->GlueCount = 0;

  p->OrderFall = p->MaxOrder;
  p->RunLength = p->InitRL = -(Int32)((p->MaxOrder < 12) ? p->MaxOrder : 12) - 1;
  p->PrevSuccess = 0;

  {
    CPpmd8_Context *mc = (PPMD8_CTX_PTR)(void *)(p->HiUnit -= UNIT_SIZE); /* AllocContext(p); */
    CPpmd_State *s = (CPpmd_State *)p->LoUnit; /* Ppmd8_AllocUnits(p, PPMD_NUM_INDEXES - 1); */
    
    p->LoUnit += U2B(256 / 2);
    p->MaxContext = p->MinContext = mc;
    p->FoundState = s;
    mc->Flags = 0;
    mc->NumStats = 256 - 1;
    mc->Union2.SummFreq = 256 + 1;
    mc->Union4.Stats = REF(s);
    mc->Suffix = 0;

    for (i = 0; i < 256; i++, s++)
    {
      s->Symbol = (Byte)i;
      s->Freq = 1;
      Ppmd8State_SetSuccessor(s, 0);
    }
  }

  
  
  
  
  
  
  
  
  
  
  
  for (i = m = 0; m < 25; m++)
  {
    while (p->NS2Indx[i] == m)
      i++;
    for (k = 0; k < 8; k++)
    {
      unsigned r;
      UInt16 *dest = p->BinSumm[m] + k;
      const UInt16 val = (UInt16)(PPMD_BIN_SCALE - PPMD8_kInitBinEsc[k] / (i + 1));
      for (r = 0; r < 64; r += 8)
        dest[r] = val;
    }
  }

  for (i = m = 0; m < 24; m++)
  {
    unsigned summ;
    CPpmd_See *s;
    while (p->NS2Indx[(size_t)i + 3] == m + 3)
      i++;
    s = p->See[m];
    summ = ((2 * i + 5) << (PPMD_PERIOD_BITS - 4));
    for (k = 0; k < 32; k++, s++)
    {
      s->Summ = (UInt16)summ;
      s->Shift = (PPMD_PERIOD_BITS - 4);
      s->Count = 7;
    }
  }

  p->DummySee.Summ = 0; /* unused */
  p->DummySee.Shift = PPMD_PERIOD_BITS;
  p->DummySee.Count = 64; /* unused */
}


void Ppmd8_Init(CPpmd8 *p, unsigned maxOrder, unsigned restoreMethod)
{
  p->MaxOrder = maxOrder;
  p->RestoreMethod = restoreMethod;
  Ppmd8_RestartModel(p);
}


#define FLAG_RESCALED  (1 << 2)
// #define FLAG_SYM_HIGH  (1 << 3)
#define FLAG_PREV_HIGH (1 << 4)

#define HiBits_Prepare(sym) ((unsigned)(sym) + 0xC0)

#define HiBits_Convert_3(flags) (((flags) >> (8 - 3)) & (1 << 3))
#define HiBits_Convert_4(flags) (((flags) >> (8 - 4)) & (1 << 4))

#define PPMD8_HiBitsFlag_3(sym) HiBits_Convert_3(HiBits_Prepare(sym))
#define PPMD8_HiBitsFlag_4(sym) HiBits_Convert_4(HiBits_Prepare(sym))

// #define PPMD8_HiBitsFlag_3(sym) (0x08 * ((sym) >= 0x40))
// #define PPMD8_HiBitsFlag_4(sym) (0x10 * ((sym) >= 0x40))

/*
Refresh() is called when we remove some symbols (successors) in context.
It increases Escape_Freq for sum of all removed symbols.
*/

static void Refresh(CPpmd8 *p, PPMD8_CTX_PTR ctx, unsigned oldNU, unsigned scale)
{
  unsigned i = ctx->NumStats, escFreq, sumFreq, flags;
  CPpmd_State *s = (CPpmd_State *)ShrinkUnits(p, STATS(ctx), oldNU, (i + 2) >> 1);
  ctx->Union4.Stats = REF(s);

  // #ifdef PPMD8_FREEZE_SUPPORT
  /*
    (ctx->Union2.SummFreq >= ((UInt32)1 << 15)) can be in FREEZE mode for some files.
    It's not good for range coder. So new versions of support fix:
       -   original PPMdI code rev.1
       +   original PPMdI code rev.2
       -   7-Zip default ((PPMD8_FREEZE_SUPPORT is not defined)
       +   7-Zip (p->RestoreMethod >= PPMD8_RESTORE_METHOD_FREEZE)
    if we       use that fixed line, we can lose compatibility with some files created before fix
    if we don't use that fixed line, the program can work incorrectly in FREEZE mode in rare case.
  */
  // if (p->RestoreMethod >= PPMD8_RESTORE_METHOD_FREEZE)
  {
    scale |= (ctx->Union2.SummFreq >= ((UInt32)1 << 15));
  }
  // #endif



  flags = HiBits_Prepare(s->Symbol);
  {
    unsigned freq = s->Freq;
    escFreq = ctx->Union2.SummFreq - freq;
    freq = (freq + scale) >> scale;
    sumFreq = freq;
    s->Freq = (Byte)freq;
  }
 
  do
  {
    unsigned freq = (++s)->Freq;
    escFreq -= freq;
    freq = (freq + scale) >> scale;
    sumFreq += freq;
    s->Freq = (Byte)freq;
    flags |= HiBits_Prepare(s->Symbol);
  }
  while (--i);
  
  ctx->Union2.SummFreq = (UInt16)(sumFreq + ((escFreq + scale) >> scale));
  ctx->Flags = (Byte)((ctx->Flags & (FLAG_PREV_HIGH + FLAG_RESCALED * scale)) + HiBits_Convert_3(flags));
}


Z7_FORCE_INLINE static void SWAP_STATES(CPpmd_State *t1, CPpmd_State *t2)
{
  UInt32 a0;
  UInt16 a1;
  UInt32 b0;
  UInt16 b1;
  memcpy(&a0, t1, 4);
  memcpy(&a1, (Byte *)t1 + 4, 2);
  memcpy(&b0, t2, 4);
  memcpy(&b1, (Byte *)t2 + 4, 2);
  memcpy(t1, &b0, 4);
  memcpy((Byte *)t1 + 4, &b1, 2);
  memcpy(t2, &a0, 4);
  memcpy((Byte *)t2 + 4, &a1, 2);
}


/*
CutOff() reduces contexts:
  It conversts Successors at MaxOrder to another Contexts to NULL-Successors
  It removes RAW-Successors and NULL-Successors that are not Order-0
      and it removes contexts when it has no Successors.
  if the (Union4.Stats) is close to (UnitsStart), it moves it up.
*/

static CPpmd_Void_Ref CutOff(CPpmd8 *p, PPMD8_CTX_PTR ctx, unsigned order)
{
  int ns = ctx->NumStats;
  unsigned nu;
  CPpmd_State *stats;
  
  if (ns == 0)
  {
    CPpmd_State *s = ONE_STATE(ctx);
    CPpmd_Void_Ref successor = SUCCESSOR(s);
    if ((Byte *)Ppmd8_GetPtr(p, successor) >= p->UnitsStart)
    {
      if (order < p->MaxOrder)
        successor = CutOff(p, CTX(successor), order + 1);
      else
        successor = 0;
      Ppmd8State_SetSuccessor(s, successor);
      if (successor || order <= 9) /* O_BOUND */
        return REF(ctx);
    }
    SpecialFreeUnit(p, ctx);
    return 0;
  }

  nu = ((unsigned)ns + 2) >> 1;
  // ctx->Union4.Stats = STATS_REF(MoveUnitsUp(p, STATS(ctx), nu));
  {
    unsigned indx = U2I(nu);
    stats = STATS(ctx);

    if ((UInt32)((Byte *)stats - p->UnitsStart) <= (1 << 14)
        && (CPpmd_Void_Ref)ctx->Union4.Stats <= p->FreeList[indx])
    {
      void *ptr = Ppmd8_RemoveNode(p, indx);
      ctx->Union4.Stats = STATS_REF(ptr);
      MEM_12_CPY(ptr, (const void *)stats, nu)
      if ((Byte *)stats != p->UnitsStart)
        Ppmd8_InsertNode(p, stats, indx);
      else
        p->UnitsStart += U2B(I2U(indx));
      stats = (CPpmd_State *)ptr;
    }
  }

  {
    CPpmd_State *s = stats + (unsigned)ns;
    do
    {
      CPpmd_Void_Ref successor = SUCCESSOR(s);
      if ((Byte *)Ppmd8_GetPtr(p, successor) < p->UnitsStart)
      {
        CPpmd_State *s2 = stats + (unsigned)(ns--);
        if (order)
        {
          if (s != s2)
            *s = *s2;
        }
        else
        {
          SWAP_STATES(s, s2);
          Ppmd8State_SetSuccessor(s2, 0);
        }
      }
      else
      {
        if (order < p->MaxOrder)
          Ppmd8State_SetSuccessor(s, CutOff(p, CTX(successor), order + 1));
        else
          Ppmd8State_SetSuccessor(s, 0);
      }
    }
    while (--s >= stats);
  }
  
  if (ns != ctx->NumStats && order)
  {
    if (ns < 0)
    {
      FreeUnits(p, stats, nu);
      SpecialFreeUnit(p, ctx);
      return 0;
    }
    ctx->NumStats = (Byte)ns;
    if (ns == 0)
    {
      const Byte sym = stats->Symbol;
      ctx->Flags = (Byte)((ctx->Flags & FLAG_PREV_HIGH) + PPMD8_HiBitsFlag_3(sym));
      // *ONE_STATE(ctx) = *stats;
      ctx->Union2.State2.Symbol = sym;
      ctx->Union2.State2.Freq = (Byte)(((unsigned)stats->Freq + 11) >> 3);
      ctx->Union4.State4.Successor_0 = stats->Successor_0;
      ctx->Union4.State4.Successor_1 = stats->Successor_1;
      FreeUnits(p, stats, nu);
    }
    else
    {
      Refresh(p, ctx, nu, ctx->Union2.SummFreq > 16 * (unsigned)ns);
    }
  }
  
  return REF(ctx);
}



#ifdef PPMD8_FREEZE_SUPPORT

/*
RemoveBinContexts()
  It conversts Successors at MaxOrder to another Contexts to NULL-Successors
  It changes RAW-Successors to NULL-Successors
  removes Bin Context without Successor, if suffix of that context is also binary.
*/

static CPpmd_Void_Ref RemoveBinContexts(CPpmd8 *p, PPMD8_CTX_PTR ctx, unsigned order)
{
  if (!ctx->NumStats)
  {
    CPpmd_State *s = ONE_STATE(ctx);
    CPpmd_Void_Ref successor = SUCCESSOR(s);
    if ((Byte *)Ppmd8_GetPtr(p, successor) >= p->UnitsStart && order < p->MaxOrder)
      successor = RemoveBinContexts(p, CTX(successor), order + 1);
    else
      successor = 0;
    Ppmd8State_SetSuccessor(s, successor);
    /* Suffix context can be removed already, since different (high-order)
       Successors may refer to same context. So we check Flags == 0xFF (Stamp == EMPTY_NODE) */
    if (!successor && (!SUFFIX(ctx)->NumStats || SUFFIX(ctx)->Flags == 0xFF))
    {
      FreeUnits(p, ctx, 1);
      return 0;
    }
  }
  else
  {
    CPpmd_State *s = STATS(ctx) + ctx->NumStats;
    do
    {
      CPpmd_Void_Ref successor = SUCCESSOR(s);
      if ((Byte *)Ppmd8_GetPtr(p, successor) >= p->UnitsStart && order < p->MaxOrder)
        Ppmd8State_SetSuccessor(s, RemoveBinContexts(p, CTX(successor), order + 1));
      else
        Ppmd8State_SetSuccessor(s, 0);
    }
    while (--s >= STATS(ctx));
  }
  
  return REF(ctx);
}

#endif



static UInt32 GetUsedMemory(const CPpmd8 *p)
{
  UInt32 v = 0;
  unsigned i;
  for (i = 0; i < PPMD_NUM_INDEXES; i++)
    v += p->Stamps[i] * I2U(i);
  return p->Size - (UInt32)(p->HiUnit - p->LoUnit) - (UInt32)(p->UnitsStart - p->Text) - U2B(v);
}

#ifdef PPMD8_FREEZE_SUPPORT
  #define RESTORE_MODEL(c1, fSuccessor) RestoreModel(p, c1, fSuccessor)
#else
  #define RESTORE_MODEL(c1, fSuccessor) RestoreModel(p, c1)
#endif


static void RestoreModel(CPpmd8 *p, PPMD8_CTX_PTR ctxError
    #ifdef PPMD8_FREEZE_SUPPORT
    , PPMD8_CTX_PTR fSuccessor
    #endif
    )
{
  PPMD8_CTX_PTR c;
  CPpmd_State *s;
  RESET_TEXT(0)

  // we go here in cases of error of allocation for context (c1)
  // Order(MinContext) < Order(ctxError) <= Order(MaxContext)
  
  // We remove last symbol from each of contexts [p->MaxContext ... ctxError) contexts
  // So we rollback all created (symbols) before error.
  for (c = p->MaxContext; c != ctxError; c = SUFFIX(c))
    if (--(c->NumStats) == 0)
    {
      s = STATS(c);
      c->Flags = (Byte)((c->Flags & FLAG_PREV_HIGH) + PPMD8_HiBitsFlag_3(s->Symbol));
      // *ONE_STATE(c) = *s;
      c->Union2.State2.Symbol = s->Symbol;
      c->Union2.State2.Freq = (Byte)(((unsigned)s->Freq + 11) >> 3);
      c->Union4.State4.Successor_0 = s->Successor_0;
      c->Union4.State4.Successor_1 = s->Successor_1;

      SpecialFreeUnit(p, s);
    }
    else
    {
      /* Refresh() can increase Escape_Freq on value of Freq of last symbol, that was added before error.
         so the largest possible increase for Escape_Freq is (8) from value before ModelUpoadet() */
      Refresh(p, c, ((unsigned)c->NumStats + 3) >> 1, 0);
    }
 
  // increase Escape Freq for context [ctxError ... p->MinContext)
  for (; c != p->MinContext; c = SUFFIX(c))
    if (c->NumStats == 0)
    {
      // ONE_STATE(c)
      c->Union2.State2.Freq = (Byte)(((unsigned)c->Union2.State2.Freq + 1) >> 1);
    }
    else if ((c->Union2.SummFreq = (UInt16)(c->Union2.SummFreq + 4)) > 128 + 4 * c->NumStats)
      Refresh(p, c, ((unsigned)c->NumStats + 2) >> 1, 1);

  #ifdef PPMD8_FREEZE_SUPPORT
  if (p->RestoreMethod > PPMD8_RESTORE_METHOD_FREEZE)
  {
    p->MaxContext = fSuccessor;
    p->GlueCount += !(p->Stamps[1] & 1); // why?
  }
  else if (p->RestoreMethod == PPMD8_RESTORE_METHOD_FREEZE)
  {
    while (p->MaxContext->Suffix)
      p->MaxContext = SUFFIX(p->MaxContext);
    RemoveBinContexts(p, p->MaxContext, 0);
    // we change the current mode to (PPMD8_RESTORE_METHOD_FREEZE + 1)
    p->RestoreMethod = PPMD8_RESTORE_METHOD_FREEZE + 1;
    p->GlueCount = 0;
    p->OrderFall = p->MaxOrder;
  }
  else
  #endif
  if (p->RestoreMethod == PPMD8_RESTORE_METHOD_RESTART || GetUsedMemory(p) < (p->Size >> 1))
    Ppmd8_RestartModel(p);
  else
  {
    while (p->MaxContext->Suffix)
      p->MaxContext = SUFFIX(p->MaxContext);
    do
    {
      CutOff(p, p->MaxContext, 0);
      ExpandTextArea(p);
    }
    while (GetUsedMemory(p) > 3 * (p->Size >> 2));
    p->GlueCount = 0;
    p->OrderFall = p->MaxOrder;
  }
  p->MinContext = p->MaxContext;
}



Z7_NO_INLINE
static PPMD8_CTX_PTR Ppmd8_CreateSuccessors(CPpmd8 *__restrict p, BoolInt skip, CPpmd_State *s1, PPMD8_CTX_PTR c)
{

  Byte *const base = p->Base;
  CPpmd_Byte_Ref upBranch = (CPpmd_Byte_Ref)SUCCESSOR(p->FoundState);
  Byte newSym, newFreq, flags;
  unsigned numPs = 0;
  CPpmd_State *ps[PPMD8_MAX_ORDER + 1]; /* fixed over Shkarin's code. Maybe it could work without + 1 too. */
  
  if (!skip)
    ps[numPs++] = p->FoundState;
  
  while (c->Suffix)
  {
    CPpmd_Void_Ref successor;
    CPpmd_State *s;
    c = Ppmd8_CTXB(base, c->Suffix);
    
    if (s1) { s = s1; s1 = NULL; }
    else if (c->NumStats != 0)
    {
      Byte sym = p->FoundState->Symbol;
      for (s = Ppmd8_STATSB(base, c); s->Symbol != sym; s++);
      if (s->Freq < MAX_FREQ - 9) { s->Freq++; c->Union2.SummFreq++; }
    }
    else
    {
      s = ONE_STATE(c);
      s->Freq = (Byte)(s->Freq + (!SUFFIX(c)->NumStats & (s->Freq < 24)));
    }
    successor = SUCCESSOR(s);
    if (successor != upBranch)
    {

      c = Ppmd8_CTXB(base, (CPpmd8_Context_Ref)successor);
      if (numPs == 0)
      {
        
       
        return c;
      }
      break;
    }
    ps[numPs++] = s;
  }
  
  
  
  
  
  newSym = *(const Byte *)(void *)(base + upBranch);
  upBranch++;
  flags = (Byte)(PPMD8_HiBitsFlag_4(p->FoundState->Symbol) + PPMD8_HiBitsFlag_3(newSym));
  
  if (c->NumStats == 0)
    newFreq = c->Union2.State2.Freq;
  else
  {
    UInt32 cf, s0;
    CPpmd_State *s;
    for (s = Ppmd8_STATSB(base, c); s->Symbol != newSym; s++);
    cf = (UInt32)s->Freq - 1;
    s0 = (UInt32)c->Union2.SummFreq - c->NumStats - cf;
    /*
    

      max(newFreq)= (s->Freq - 1), when (s0 == 1)


    */
    newFreq = (Byte)(1 + ((2 * cf <= s0) ? (5 * cf > s0) : ((cf + 2 * s0 - 3) / s0)));
  }



  do
  {
    PPMD8_CTX_PTR c1;
    /* = AllocContext(p); */
    if (p->HiUnit != p->LoUnit)
      c1 = (PPMD8_CTX_PTR)(void *)(p->HiUnit -= UNIT_SIZE);
    else if (p->FreeList[0] != 0)
      c1 = (PPMD8_CTX_PTR)Ppmd8_RemoveNode(p, 0);
    else
    {
      c1 = (PPMD8_CTX_PTR)Ppmd8_AllocUnitsRare(p, 0);
      if (!c1)
        return NULL;
    }
    #ifdef MY_CPU_BE
    c1->Flags = flags;
    c1->NumStats = 0;
    c1->Union2.State2.Symbol = newSym;
    c1->Union2.State2.Freq = newFreq;
    Ppmd8State_SetSuccessor(ONE_STATE(c1), upBranch);
    c1->Suffix = REF(c);
    #else
    {
      const UInt32 w0 = ((UInt32)flags << 8) | ((UInt32)newSym << 16) | ((UInt32)newFreq << 24);
      const UInt32 w1 = (UInt32)upBranch;
      const UInt32 w2 = Ppmd8_REFB(base, c);
      memcpy(c1, &w0, 4);
      memcpy((Byte *)c1 + 4, &w1, 4);
      memcpy((Byte *)c1 + 8, &w2, 4);
    }
    #endif
    Ppmd8State_SetSuccessor(ps[--numPs], Ppmd8_REFB(base, c1));
    c = c1;
  }
  while (numPs != 0);
  
  return c;
}


static PPMD8_CTX_PTR ReduceOrder(CPpmd8 *p, CPpmd_State *s1, PPMD8_CTX_PTR c)
{
  CPpmd_State *s = NULL;
  PPMD8_CTX_PTR c1 = c;
  CPpmd_Void_Ref upBranch = REF(p->Text);
  
  #ifdef PPMD8_FREEZE_SUPPORT
  /* The BUG in Shkarin's code was fixed: ps could overflow in CUT_OFF mode. */
  CPpmd_State *ps[PPMD8_MAX_ORDER + 1];
  unsigned numPs = 0;
  ps[numPs++] = p->FoundState;
  #endif

  Ppmd8State_SetSuccessor(p->FoundState, upBranch);
  p->OrderFall++;

  for (;;)
  {
    if (s1)
    {
      c = SUFFIX(c);
      s = s1;
      s1 = NULL;
    }
    else
    {
      if (!c->Suffix)
      {
        #ifdef PPMD8_FREEZE_SUPPORT
        if (p->RestoreMethod > PPMD8_RESTORE_METHOD_FREEZE)
        {
          do { Ppmd8State_SetSuccessor(ps[--numPs], REF(c)); } while (numPs);
          RESET_TEXT(1)
          p->OrderFall = 1;
        }
        #endif
        return c;
      }
      c = SUFFIX(c);
      if (c->NumStats)
      {
        if ((s = STATS(c))->Symbol != p->FoundState->Symbol)
          do { s++; } while (s->Symbol != p->FoundState->Symbol);
        if (s->Freq < MAX_FREQ - 9)
        {
          s->Freq = (Byte)(s->Freq + 2);
          c->Union2.SummFreq = (UInt16)(c->Union2.SummFreq + 2);
        }
      }
      else
      {
        s = ONE_STATE(c);
        s->Freq = (Byte)(s->Freq + (s->Freq < 32));
      }
    }
    if (SUCCESSOR(s))
      break;
    #ifdef PPMD8_FREEZE_SUPPORT
    ps[numPs++] = s;
    #endif
    Ppmd8State_SetSuccessor(s, upBranch);
    p->OrderFall++;
  }
  
  #ifdef PPMD8_FREEZE_SUPPORT
  if (p->RestoreMethod > PPMD8_RESTORE_METHOD_FREEZE)
  {
    c = CTX(SUCCESSOR(s));
    do { Ppmd8State_SetSuccessor(ps[--numPs], REF(c)); } while (numPs);
    RESET_TEXT(1)
    p->OrderFall = 1;
    return c;
  }
  else
  #endif
  if (SUCCESSOR(s) <= upBranch)
  {
    PPMD8_CTX_PTR successor;
    CPpmd_State *s2 = p->FoundState;
    p->FoundState = s;

    successor = Ppmd8_CreateSuccessors(p, False, NULL, c);
    if (!successor)
      Ppmd8State_SetSuccessor(s, 0);
    else
      Ppmd8State_SetSuccessor(s, REF(successor));
    p->FoundState = s2;
  }
  
  {
    CPpmd_Void_Ref successor = SUCCESSOR(s);
    if (p->OrderFall == 1 && c1 == p->MaxContext)
    {
      Ppmd8State_SetSuccessor(p->FoundState, successor);
      p->Text--;
    }
    if (successor == 0)
      return NULL;
    return CTX(successor);
  }
}



void Ppmd8_UpdateModel(CPpmd8 *p);
Z7_NO_INLINE
void Ppmd8_UpdateModel(CPpmd8 *__restrict p)
{
  Byte *const base = p->Base;
  CPpmd8_Context *const minContext = p->MinContext;
  CPpmd_Void_Ref maxSuccessor, minSuccessor = SUCCESSOR(p->FoundState);
  PPMD8_CTX_PTR c;
  unsigned s0, ns, fFreq = p->FoundState->Freq;
  Byte flag, fSymbol = p->FoundState->Symbol;
  {
  CPpmd_State *s = NULL;
  if (p->FoundState->Freq < MAX_FREQ / 4 && minContext->Suffix != 0)
  {
    /* Update Freqs in Suffix Context */

    c = Ppmd8_CTXB(base, minContext->Suffix);
    
    if (c->NumStats == 0)
    {
      s = ONE_STATE(c);
      if (s->Freq < 32)
        s->Freq++;
    }
    else
    {
      Byte sym = p->FoundState->Symbol;
      s = Ppmd8_STATSB(base, c);

      if (s->Symbol != sym)
      {
        do
        {
        
          s++;
        }
        while (s->Symbol != sym);
        
        if (s[0].Freq >= s[-1].Freq)
        {
          SWAP_STATES(&s[0], &s[-1]);
          s--;
        }
      }
      
      if (s->Freq < MAX_FREQ - 9)
      {
        s->Freq = (Byte)(s->Freq + 2);
        c->Union2.SummFreq = (UInt16)(c->Union2.SummFreq + 2);
      }
    }
  }
  
  c = p->MaxContext;
  if (p->OrderFall == 0 && minSuccessor)
  {
    PPMD8_CTX_PTR cs = Ppmd8_CreateSuccessors(p, True, s, p->MinContext);
    if (!cs)
    {
      Ppmd8State_SetSuccessor(p->FoundState, 0);
      RESTORE_MODEL(c, CTX(minSuccessor));
      return;
    }
    Ppmd8State_SetSuccessor(p->FoundState, REF(cs));
    p->MinContext = p->MaxContext = cs;
    return;
  }
  



  {
    Byte *text = p->Text;
    *text++ = p->FoundState->Symbol;
    p->Text = text;
    if (text >= p->UnitsStart)
    {
      RESTORE_MODEL(c, CTX(minSuccessor)); /* check it */
      return;
    }
    maxSuccessor = REF(text);
  }

  if (!minSuccessor)
  {
    PPMD8_CTX_PTR cs = ReduceOrder(p, s, p->MinContext);
    if (!cs)
    {
      RESTORE_MODEL(c, NULL);
      return;
    }
    minSuccessor = REF(cs);
  }
  else if ((const Byte *)(void *)(base + minSuccessor) < p->UnitsStart)
  {
    PPMD8_CTX_PTR cs = Ppmd8_CreateSuccessors(p, False, s, p->MinContext);
    if (!cs)
    {
      RESTORE_MODEL(c, NULL);
      return;
    }
    minSuccessor = REF(cs);
  }
  
  if (--p->OrderFall == 0)
  {
    maxSuccessor = minSuccessor;
    p->Text -= (p->MaxContext != p->MinContext);
  }
  #ifdef PPMD8_FREEZE_SUPPORT
  else if (p->RestoreMethod > PPMD8_RESTORE_METHOD_FREEZE)
  {
    maxSuccessor = minSuccessor;
    RESET_TEXT(0)
    p->OrderFall = 0;
  }
  #endif
  }
  
  
  
  
  
  
  
  
  
  
  
  
  
  
  
  
  
  
  
  
  
  
  
  
  

  
  
  flag = (Byte)(PPMD8_HiBitsFlag_3(fSymbol));
  s0 = minContext->Union2.SummFreq - (ns = minContext->NumStats) - fFreq;
  
  for (; c != minContext; c = Ppmd8_CTXB(base, c->Suffix))
  {
    unsigned ns1;
    UInt32 sum;
    
    if ((ns1 = c->NumStats) != 0)
    {
      if ((ns1 & 1) != 0)
      {
        /* Expand for one UNIT */
        const unsigned oldNU = (ns1 + 1) >> 1;
        const unsigned i = U2I(oldNU);
        if (i != U2I((size_t)oldNU + 1))
        {
          void *ptr = Ppmd8_AllocUnits(p, i + 1);
          void *oldPtr;
          if (!ptr)
          {
            RESTORE_MODEL(c, CTX(minSuccessor));
            return;
          }
          oldPtr = Ppmd8_STATSB(base, c);
          MEM_12_CPY(ptr, oldPtr, oldNU)
          Ppmd8_InsertNode(p, oldPtr, i);
          c->Union4.Stats = (CPpmd_State_Ref)Ppmd8_REFB(base, ptr);
        }
      }
      sum = c->Union2.SummFreq;
      /* max increase of Escape_Freq is 1 here.
         an average increase is 1/3 per symbol */
      sum += (UInt32)(unsigned)(3 * ns1 + 1 < ns);
      /* original PPMdH uses 16-bit variable for (sum) here.
         But (sum < ???). Do we need to truncate (sum) to 16-bit */
      // sum = (UInt16)sum;
    }
    else
    {
      
      CPpmd_State *s = (CPpmd_State*)Ppmd8_AllocUnits(p, 0);
      if (!s)
      {
        RESTORE_MODEL(c, CTX(minSuccessor));
        return;
      }
      {
        unsigned freq = c->Union2.State2.Freq;
        // s = *ONE_STATE(c);
        s->Symbol = c->Union2.State2.Symbol;
        s->Successor_0 = c->Union4.State4.Successor_0;
        s->Successor_1 = c->Union4.State4.Successor_1;
        // Ppmd8State_SetSuccessor(s, c->Union4.Stats);  // call it only for debug purposes to check the order of
                                              // (Successor_0 and Successor_1) in LE/BE.
        c->Union4.Stats = (CPpmd_State_Ref)Ppmd8_REFB(base, s);
        if (freq < MAX_FREQ / 4 - 1)
          freq <<= 1;
        else
          freq = MAX_FREQ - 4;

        s->Freq = (Byte)freq;

        sum = (UInt32)(freq + p->InitEsc + (ns > 2));   // Ppmd8 (> 2)
      }
    }

    {
      CPpmd_State *s = Ppmd8_STATSB(base, c) + ns1 + 1;
      UInt32 cf = 2 * (sum + 6) * (UInt32)fFreq;
      UInt32 sf = (UInt32)s0 + sum;
      s->Symbol = fSymbol;
      c->NumStats = (Byte)(ns1 + 1);
      Ppmd8State_SetSuccessor(s, maxSuccessor);
      c->Flags |= flag;
      if (cf < 6 * sf)
      {
        cf = (unsigned)1 + (cf > sf) + (cf >= 4 * sf);
        sum += 4;
        /* It can add (1, 2, 3) to Escape_Freq */
      }
      else
      {
        cf = (unsigned)4 + (cf > 9 * sf) + (cf > 12 * sf) + (cf > 15 * sf);
        sum += cf;
      }

      c->Union2.SummFreq = (UInt16)sum;
      s->Freq = (Byte)cf;
    }

  }
  p->MaxContext = p->MinContext = Ppmd8_CTXB(base, (CPpmd8_Context_Ref)minSuccessor);
}
  


Z7_NO_INLINE
static void Ppmd8_Rescale(CPpmd8 *p)
{
  unsigned i, adder, sumFreq, escFreq;
  CPpmd_State *stats = STATS(p->MinContext);
  CPpmd_State *s = p->FoundState;

  /* Sort the list by Freq */
  if (s != stats)
  {
    CPpmd_State tmp = *s;
    do
      s[0] = s[-1];
    while (--s != stats);
    *s = tmp;
  }

  sumFreq = s->Freq;
  escFreq = p->MinContext->Union2.SummFreq - sumFreq;


  
  
  
  
  adder = (p->OrderFall != 0);
  
  #ifdef PPMD8_FREEZE_SUPPORT
  adder |= (p->RestoreMethod > PPMD8_RESTORE_METHOD_FREEZE);
  #endif
  
  sumFreq = (sumFreq + 4 + adder) >> 1;
  i = p->MinContext->NumStats;
  s->Freq = (Byte)sumFreq;
  
  do
  {
    unsigned freq = (++s)->Freq;
    escFreq -= freq;
    freq = (freq + adder) >> 1;
    sumFreq += freq;
    s->Freq = (Byte)freq;
    if (freq > s[-1].Freq)
    {
      CPpmd_State tmp = *s;
      CPpmd_State *s1 = s;
      do
      {
        s1[0] = s1[-1];
      }
      while (--s1 != stats && freq > s1[-1].Freq);
      *s1 = tmp;
    }
  }
  while (--i);
  
  if (s->Freq == 0)
  {
    /* Remove all items with Freq == 0 */
    CPpmd8_Context *mc;
    unsigned numStats, numStatsNew, n0, n1;
    
    i = 0; do { i++; } while ((--s)->Freq == 0);
    
    

    
    escFreq += i;
    mc = p->MinContext;
    numStats = mc->NumStats;
    numStatsNew = numStats - i;
    mc->NumStats = (Byte)(numStatsNew);
    n0 = (numStats + 2) >> 1;
    
    if (numStatsNew == 0)
    {
    
      unsigned freq = (2 * (unsigned)stats->Freq + escFreq - 1) / escFreq;
      if (freq > MAX_FREQ / 3)
        freq = MAX_FREQ / 3;
      mc->Flags = (Byte)((mc->Flags & FLAG_PREV_HIGH) + PPMD8_HiBitsFlag_3(stats->Symbol));
      
      
      
      
      
      s = ONE_STATE(mc);
      *s = *stats;
      s->Freq = (Byte)freq;
      p->FoundState = s;
      Ppmd8_InsertNode(p, stats, U2I(n0));
      return;
    }

    n1 = (numStatsNew + 2) >> 1;
    if (n0 != n1)
      mc->Union4.Stats = STATS_REF(ShrinkUnits(p, stats, n0, n1));
    {
      // here we are for max order only. So Ppmd8_MakeEscFreq() doesn't use mc->Flags
      // but we still need current (Flags & FLAG_PREV_HIGH), if we will convert context to 1-symbol context later.
      /*
      unsigned flags = HiBits_Prepare((s = STATS(mc))->Symbol);
      i = mc->NumStats;
      do { flags |= HiBits_Prepare((++s)->Symbol); } while (--i);
      mc->Flags = (Byte)((mc->Flags & ~FLAG_SYM_HIGH) + HiBits_Convert_3(flags));
      */
    }
  }



  


  {
    CPpmd8_Context *mc = p->MinContext;
    mc->Union2.SummFreq = (UInt16)(sumFreq + escFreq - (escFreq >> 1));
    mc->Flags |= FLAG_RESCALED;
    p->FoundState = STATS(mc);
  }
}


Z7_FORCE_INLINE static CPpmd_See *Ppmd8_MakeEscFreq(CPpmd8 *p, unsigned numMasked1, UInt32 *escFreq)
{
  CPpmd_See *see;
  const CPpmd8_Context *mc = p->MinContext;
  unsigned numStats = mc->NumStats;
  if (numStats != 0xFF)
  {
    // (3 <= numStats + 2 <= 256)   (3 <= NS2Indx[3] and NS2Indx[256] === 26)
    see = p->See[(size_t)(unsigned)p->NS2Indx[(size_t)numStats + 2] - 3]
        + (mc->Union2.SummFreq > 11 * (numStats + 1))
        + 2 * (unsigned)(2 * numStats < ((unsigned)SUFFIX(mc)->NumStats + numMasked1))
        + mc->Flags;

    {
      // if (see->Summ) field is larger than 16-bit, we need only low 16 bits of Summ
      const unsigned summ = (UInt16)see->Summ; // & 0xFFFF
      const unsigned r = (summ >> see->Shift);
      see->Summ = (UInt16)(summ - r);
      *escFreq = (UInt32)(r + (r == 0));
    }
  }
  else
  {
    see = &p->DummySee;
    *escFreq = 1;
  }
  return see;
}

 
Z7_FORCE_INLINE static void Ppmd8_NextContext(CPpmd8 *p)
{
  PPMD8_CTX_PTR c = CTX(SUCCESSOR(p->FoundState));
  if (p->OrderFall == 0 && (const Byte *)c >= p->UnitsStart)
    p->MaxContext = p->MinContext = c;
  else
    Ppmd8_UpdateModel(p);
}
 

Z7_FORCE_INLINE static void Ppmd8_Update1(CPpmd8 *p)
{
  CPpmd_State *s = p->FoundState;
  unsigned freq = s->Freq;
  freq += 4;
  p->MinContext->Union2.SummFreq = (UInt16)(p->MinContext->Union2.SummFreq + 4);
  s->Freq = (Byte)freq;
  if (freq > s[-1].Freq)
  {
    SWAP_STATES(s, &s[-1]);
    p->FoundState = --s;
    if (freq > MAX_FREQ)
      Ppmd8_Rescale(p);
  }
  Ppmd8_NextContext(p);
}


Z7_FORCE_INLINE static void Ppmd8_Update1_0(CPpmd8 *p)
{
  CPpmd_State *s = p->FoundState;
  CPpmd8_Context *mc = p->MinContext;
  unsigned freq = s->Freq;
  const unsigned summFreq = mc->Union2.SummFreq;
  p->PrevSuccess = (2 * freq >= summFreq); // Ppmd8 (>=)
  p->RunLength += (Int32)p->PrevSuccess;
  mc->Union2.SummFreq = (UInt16)(summFreq + 4);
  freq += 4;
  s->Freq = (Byte)freq;
  if (freq > MAX_FREQ)
    Ppmd8_Rescale(p);
  Ppmd8_NextContext(p);
}


/*
void Ppmd8_UpdateBin(CPpmd8 *p)
{
  unsigned freq = p->FoundState->Freq;
  p->FoundState->Freq = (Byte)(freq + (freq < 196)); // Ppmd8 (196)
  p->PrevSuccess = 1;
  p->RunLength++;
  Ppmd8_NextContext(p);
}
*/

Z7_FORCE_INLINE static void Ppmd8_Update2(CPpmd8 *p)
{
  CPpmd_State *s = p->FoundState;
  unsigned freq = s->Freq;
  freq += 4;
  p->RunLength = p->InitRL;
  p->MinContext->Union2.SummFreq = (UInt16)(p->MinContext->Union2.SummFreq + 4);
  s->Freq = (Byte)freq;
  if (freq > MAX_FREQ)
    Ppmd8_Rescale(p);
  Ppmd8_UpdateModel(p);
}

/* H->I changes:
  NS2Indx
  GlueCount, and Glue method
  BinSum
  See / EscFreq
  Ppmd8_CreateSuccessors updates more suffix contexts
  Ppmd8_UpdateModel consts.
  PrevSuccess Update

Flags:
  (1 << 2) - the Context was Rescaled
  (1 << 3) - there is symbol in Stats with (sym >= 0x40) in
  (1 << 4) - main symbol of context is (sym >= 0x40)
*/

#undef RESET_TEXT
#undef FLAG_RESCALED
#undef FLAG_PREV_HIGH
#undef HiBits_Prepare
#undef HiBits_Convert_3
#undef HiBits_Convert_4
#undef PPMD8_HiBitsFlag_3
#undef PPMD8_HiBitsFlag_4
#undef RESTORE_MODEL

#undef MAX_FREQ
#undef UNIT_SIZE
#undef U2B
#undef U2I
#undef I2U

#undef REF
#undef STATS_REF
#undef CTX
#undef STATS
#undef ONE_STATE
#undef SUFFIX
#undef NODE
#undef EMPTY_NODE
#undef MEM_12_CPY
#undef SUCCESSOR
#undef SWAP_STATES
/* Ppmd8Enc.c -- Ppmd8 (PPMdI) Encoder
2023-09-07 : Igor Pavlov : Public domain
This code is based on:
  PPMd var.I (2002): Dmitry Shkarin : Public domain
  Carryless rangecoder (1999): Dmitry Subbotin : Public domain */



struct Ppmd8_RangeLocalState {
  UInt32 Range;
  UInt32 Low;
  UInt32 Code;
};

struct Ppmd8_RangeLocalStore {
  CPpmd8 *p;
  Ppmd8_RangeLocalState *s;
  ~Ppmd8_RangeLocalStore() {
    p->Range = s->Range;
    p->Low = s->Low;
    p->Code = s->Code;
  }
};

#define kTop ((UInt32)1 << 24)
#define kBot ((UInt32)1 << 15)

#define WRITE_BYTE(pp) IByteOut_Write((pp)->Stream.Out, (Byte)(R->Low >> 24))

void Ppmd8_Flush_RangeEnc(CPpmd8 *p)
{
  Ppmd8_RangeLocalState rc_obj{p->Range, p->Low, p->Code};
  Ppmd8_RangeLocalState *rc = &rc_obj;
  Ppmd8_RangeLocalStore rc_store{p, rc};
  unsigned i;
  for (i = 0; i < 4; i++, rc->Low <<= 8 )
    IByteOut_Write(p->Stream.Out, (Byte)(rc->Low >> 24));
}






#define RC_NORM(pp) \
  while ((R->Low ^ (R->Low + R->Range)) < kTop \
    || (R->Range < kBot && ((R->Range = (0 - R->Low) & (kBot - 1)), 1))) \
    { WRITE_BYTE(pp); R->Range <<= 8; R->Low <<= 8; }













// we must use only one type of Normalization from two: LOCAL or REMOTE
#define RC_NORM_LOCAL(p)    // RC_NORM(p)
#define RC_NORM_REMOTE(p)   RC_NORM(p)

// #define RC_PRE(total) p->Range /= total;
// #define RC_PRE(total)

#define R rc




Z7_FORCE_INLINE
// Z7_NO_INLINE
static void Ppmd8_RangeEnc_Encode(Ppmd8_RangeLocalState *rc, UInt32 start, UInt32 size, UInt32 total)
{
  R->Low += start * (R->Range /= total);
  R->Range *= size;
  RC_NORM_LOCAL(p)
}










#define RC_Encode(start, size, total)  Ppmd8_RangeEnc_Encode(rc, start, size, total);
#define RC_EncodeFinal(start, size, total)  RC_Encode(start, size, total)  RC_NORM_REMOTE(p)

#define CTX(ref) ((CPpmd8_Context *)Ppmd8_GetContext(p, ref))

// typedef CPpmd8_Context * CTX_PTR;
#define SUCCESSOR(p) Ppmd_GET_SUCCESSOR(p)

void Ppmd8_UpdateModel(CPpmd8 *p);

#define MASK(sym)  ((Byte)(0 - (p->MaskTag[(sym)] != p->MaskGeneration)))
#define MASK0(sym) (p->MaskTag[(sym)] = p->MaskGeneration)

// Z7_FORCE_INLINE
// static
void Ppmd8_EncodeSymbol(CPpmd8 *__restrict p, int symbol)
{
  Ppmd8_RangeLocalState rc_obj{p->Range, p->Low, p->Code};
  Ppmd8_RangeLocalState *rc = &rc_obj;
  Ppmd8_RangeLocalStore rc_store{p, rc};
  Byte *const base = p->Base;
  
  if (p->MinContext->NumStats != 0)
  {
    CPpmd_State *s = Ppmd8_STATSB(base, p->MinContext);
    UInt32 sum;
    unsigned i;
    UInt32 summFreq = p->MinContext->Union2.SummFreq;
    
    PPMD8_CORRECT_SUM_RANGE(rc, summFreq)

    // RC_PRE(summFreq);

    if (s->Symbol == symbol)
    {

      RC_EncodeFinal(0, s->Freq, summFreq)
      p->FoundState = s;
      Ppmd8_Update1_0(p);
      return;
    }
    p->PrevSuccess = 0;
    sum = s->Freq;
    i = p->MinContext->NumStats;
    do
    {
      if ((++s)->Symbol == symbol)
      {

        RC_EncodeFinal(sum, s->Freq, summFreq)
        p->FoundState = s;
        Ppmd8_Update1(p);
        return;
      }
      sum += s->Freq;
    }
    while (--i);
    
    
    RC_Encode(sum, summFreq - sum, summFreq)
    
    
    p->MaskGeneration++;
    // MASK(s->Symbol) = 0;
    // i = p->MinContext->NumStats;
    // do { MASK((--s)->Symbol) = 0; } while (--i);
    {
      CPpmd_State *s2 = Ppmd8_STATSB(base, p->MinContext);
      MASK0(s->Symbol);
      do
      {
        const unsigned sym0 = s2[0].Symbol;
        const unsigned sym1 = s2[1].Symbol;
        s2 += 2;
        MASK0(sym0);
        MASK0(sym1);
      }
      while (s2 < s);
    }
  }
  else
  {
    UInt16 *prob = Ppmd8_GetBinSumm(p);
    CPpmd_State *s = Ppmd8Context_OneState(p->MinContext);
    UInt32 pr = *prob;
    const UInt32 bound = (R->Range >> 14) * pr;
    pr = PPMD_UPDATE_PROB_1(pr);
    if (s->Symbol == symbol)
    {
      *prob = (UInt16)(pr + (1 << PPMD_INT_BITS));
      // RangeEnc_EncodeBit_0(p, bound);
      R->Range = bound;
      RC_NORM(p)

      // p->FoundState = s;
      // Ppmd8_UpdateBin(p);
      {
        const unsigned freq = s->Freq;
        CPpmd8_Context *c = Ppmd8_CTXB(base, (CPpmd8_Context_Ref)SUCCESSOR(s));
        p->FoundState = s;
        p->PrevSuccess = 1;
        p->RunLength++;
        s->Freq = (Byte)(freq + (freq < 196)); // Ppmd8 (196)
        // NextContext(p);
        if (p->OrderFall == 0 && (const Byte *)c >= p->UnitsStart)
          p->MaxContext = p->MinContext = c;
        else
          Ppmd8_UpdateModel(p);
      }
      return;
    }

    *prob = (UInt16)pr;
    p->InitEsc = p->ExpEscape[pr >> 10];
    // RangeEnc_EncodeBit_1(p, bound);
    R->Low += bound;
    R->Range = (R->Range & ~((UInt32)PPMD_BIN_SCALE - 1)) - bound;
    RC_NORM_LOCAL(p)

    p->MaskGeneration++;
    MASK0(s->Symbol);
    p->PrevSuccess = 0;
  }

  for (;;)
  {
    CPpmd_See *see;
    CPpmd_State *s;
    UInt32 sum, escFreq;
    CPpmd8_Context *mc;
    unsigned i, numMasked;

    RC_NORM_REMOTE(p)

    mc = p->MinContext;
    numMasked = mc->NumStats;

    do
    {
      p->OrderFall++;
      if (!mc->Suffix)
        return; /* EndMarker (symbol = -1) */
      mc = Ppmd8_CTXB(base, (CPpmd8_Context_Ref)mc->Suffix);

    }
    while (mc->NumStats == numMasked);
    
    p->MinContext = mc;

    see = Ppmd8_MakeEscFreq(p, numMasked, &escFreq);
    
    
    
    
    
    
    
    
    

    
    
    
    
    
    

    
    
    
    
    
    
    
    s = Ppmd8_STATSB(base, p->MinContext);
    sum = 0;
    i = (unsigned)p->MinContext->NumStats + 1;

    do
    {
      const unsigned cur = s->Symbol;
      if ((int)cur == symbol)
      {
        const UInt32 low = sum;
        const UInt32 freq = s->Freq;
        unsigned num2;

        Ppmd_See_UPDATE(see)
        p->FoundState = s;
        sum += escFreq;

        num2 = i / 2;
        i &= 1;
        sum += freq & (0 - (UInt32)i);
        if (num2 != 0)
        {
          s += i;
          do
          {
            const unsigned sym0 = s[0].Symbol;
            const unsigned sym1 = s[1].Symbol;
            s += 2;
            sum += (s[-2].Freq & (unsigned)(MASK(sym0)));
            sum += (s[-1].Freq & (unsigned)(MASK(sym1)));
          }
          while (--num2);
        }

        PPMD8_CORRECT_SUM_RANGE(rc, sum)

        RC_EncodeFinal(low, freq, sum)
        Ppmd8_Update2(p);
        return;
      }
      sum += (s->Freq & (unsigned)(MASK(cur)));
      s++;
    }
    while (--i);
    
    {
      UInt32 total = sum + escFreq;
      see->Summ = (UInt16)(see->Summ + total);
      PPMD8_CORRECT_SUM_RANGE(rc, total)

      RC_Encode(sum, total - sum, total)
    }

    {
      const CPpmd_State *s2 = Ppmd8_STATSB(base, p->MinContext);
      s--;
      MASK0(s->Symbol);
      do
      {
        const unsigned sym0 = s2[0].Symbol;
        const unsigned sym1 = s2[1].Symbol;
        s2 += 2;
        MASK0(sym0);
        MASK0(sym1);
      }
      while (s2 < s);
    }
  }
}









#undef kTop
#undef kBot
#undef WRITE_BYTE
#undef RC_NORM_BASE
#undef RC_NORM_1
#undef RC_NORM
#undef RC_NORM_LOCAL
#undef RC_NORM_REMOTE
#undef R
#undef RC_Encode
#undef RC_EncodeFinal

#undef CTX
#undef SUCCESSOR
#undef MASK
#undef MASK0
/* Ppmd8Dec.c -- Ppmd8 (PPMdI) Decoder
2023-09-07 : Igor Pavlov : Public domain
This code is based on:
  PPMd var.I (2002): Dmitry Shkarin : Public domain
  Carryless rangecoder (1999): Dmitry Subbotin : Public domain */



#define kTop ((UInt32)1 << 24)
#define kBot ((UInt32)1 << 15)

#define READ_BYTE(p) IByteIn_Read((p)->Stream.In)

BoolInt Ppmd8_Init_RangeDec(CPpmd8 *p)
{
  unsigned i;
  p->Code = 0;
  p->Range = 0xFFFFFFFF;
  p->Low = 0;
  
  for (i = 0; i < 4; i++)
    p->Code = (p->Code << 8) | READ_BYTE(p);
  return (p->Code < 0xFFFFFFFF);
}

#define RC_NORM(pp) \
  while ((R->Low ^ (R->Low + R->Range)) < kTop \
    || (R->Range < kBot && ((R->Range = (0 - R->Low) & (kBot - 1)), 1))) { \
      R->Code = (R->Code << 8) | READ_BYTE(pp); \
      R->Range <<= 8; R->Low <<= 8; }

// we must use only one type of Normalization from two: LOCAL or REMOTE
#define RC_NORM_LOCAL(p)    // RC_NORM(p)
#define RC_NORM_REMOTE(p)   RC_NORM(p)

#define R rc

Z7_FORCE_INLINE
// Z7_NO_INLINE
static void Ppmd8_RD_Decode(Ppmd8_RangeLocalState *rc, UInt32 start, UInt32 size)
{
  start *= R->Range;
  R->Low += start;
  R->Code -= start;
  R->Range *= size;
  RC_NORM_LOCAL(rc)
}

#define RC_Decode(start, size)  Ppmd8_RD_Decode(rc, start, size);
#define RC_DecodeFinal(start, size)  RC_Decode(start, size)  RC_NORM_REMOTE(p)
#define RC_GetThreshold(total)  (R->Code / (R->Range /= (total)))


#define CTX(ref) ((CPpmd8_Context *)Ppmd8_GetContext(p, ref))
// typedef CPpmd8_Context * CTX_PTR;
#define SUCCESSOR(p) Ppmd_GET_SUCCESSOR(p)
void Ppmd8_UpdateModel(CPpmd8 *p);

#define MASK(sym)  ((Byte)(0 - (p->MaskTag[(sym)] != p->MaskGeneration)))
#define MASK0(sym) (p->MaskTag[(sym)] = p->MaskGeneration)


int Ppmd8_DecodeSymbol(CPpmd8 *__restrict p)
{
  Ppmd8_RangeLocalState rc_obj{p->Range, p->Low, p->Code};
  Ppmd8_RangeLocalState *rc = &rc_obj;
  Ppmd8_RangeLocalStore rc_store{p, rc};
  Byte *const base = p->Base;

  if (p->MinContext->NumStats != 0)
  {
    CPpmd_State *s = Ppmd8_STATSB(base, p->MinContext);
    unsigned i;
    UInt32 count, hiCnt;
    UInt32 summFreq = p->MinContext->Union2.SummFreq;

    PPMD8_CORRECT_SUM_RANGE(rc, summFreq)


    count = RC_GetThreshold(summFreq);
    hiCnt = count;
    
    if ((Int32)(count -= s->Freq) < 0)
    {
      Byte sym;
      RC_DecodeFinal(0, s->Freq)
      p->FoundState = s;
      sym = s->Symbol;
      Ppmd8_Update1_0(p);
      return sym;
    }
    
    p->PrevSuccess = 0;
    i = p->MinContext->NumStats;
    
    do
    {
      if ((Int32)(count -= (++s)->Freq) < 0)
      {
        Byte sym;
        RC_DecodeFinal((hiCnt - count) - s->Freq, s->Freq)
        p->FoundState = s;
        sym = s->Symbol;
        Ppmd8_Update1(p);
        return sym;
      }
    }
    while (--i);
    
    if (hiCnt >= summFreq)
      return PPMD8_SYM_ERROR;

    hiCnt -= count;
    RC_Decode(hiCnt, summFreq - hiCnt)
    
    
    p->MaskGeneration++;
    // i = p->MinContext->NumStats - 1;
    // do { MASK((--s)->Symbol) = 0; } while (--i);
    {
      CPpmd_State *s2 = Ppmd8_STATSB(base, p->MinContext);
      MASK0(s->Symbol);
      do
      {
        const unsigned sym0 = s2[0].Symbol;
        const unsigned sym1 = s2[1].Symbol;
        s2 += 2;
        MASK0(sym0);
        MASK0(sym1);
      }
      while (s2 < s);
    }
  }
  else
  {
    CPpmd_State *s = Ppmd8Context_OneState(p->MinContext);
    UInt16 *prob = Ppmd8_GetBinSumm(p);
    UInt32 pr = *prob;
    UInt32 size0 = (R->Range >> 14) * pr;
    pr = PPMD_UPDATE_PROB_1(pr);
    
    if (R->Code < size0)
    {
      Byte sym;
      *prob = (UInt16)(pr + (1 << PPMD_INT_BITS));
      
      // RangeDec_DecodeBit0(size0);
      R->Range = size0;
      RC_NORM(p)
      
      
        
      // sym = (p->FoundState = Ppmd8Context_OneState(p->MinContext))->Symbol;
      // Ppmd8_UpdateBin(p);
      {
        unsigned freq = s->Freq;
        CPpmd8_Context *c = Ppmd8_CTXB(base, (CPpmd8_Context_Ref)SUCCESSOR(s));
        sym = s->Symbol;
        p->FoundState = s;
        p->PrevSuccess = 1;
        p->RunLength++;
        s->Freq = (Byte)(freq + (freq < 196));
        // NextContext(p);
        if (p->OrderFall == 0 && (const Byte *)c >= p->UnitsStart)
          p->MaxContext = p->MinContext = c;
        else
          Ppmd8_UpdateModel(p);
      }
      return sym;
    }
    
    *prob = (UInt16)pr;
    p->InitEsc = p->ExpEscape[pr >> 10];
    
    // RangeDec_DecodeBit1(rc2, size0);
    R->Low += size0;
    R->Code -= size0;
    R->Range = (R->Range & ~((UInt32)PPMD_BIN_SCALE - 1)) - size0;
    RC_NORM_LOCAL(p)
    
    p->MaskGeneration++;
    MASK0(Ppmd8Context_OneState(p->MinContext)->Symbol);
    p->PrevSuccess = 0;
  }
  
  for (;;)
  {
    CPpmd_State *s, *s2;
    UInt32 freqSum, count, hiCnt;
    UInt32 freqSum2;
    CPpmd_See *see;
    CPpmd8_Context *mc;
    unsigned numMasked;
    RC_NORM_REMOTE(p)
    mc = p->MinContext;
    numMasked = mc->NumStats;
    
    do
    {
      p->OrderFall++;
      if (!mc->Suffix)
        return PPMD8_SYM_END;
      mc = Ppmd8_CTXB(base, (CPpmd8_Context_Ref)mc->Suffix);
    }
    while (mc->NumStats == numMasked);
    
    s = Ppmd8_STATSB(base, mc);

    {
      unsigned num = (unsigned)mc->NumStats + 1;
      unsigned num2 = num / 2;

      num &= 1;
      hiCnt = (s->Freq & (UInt32)(MASK(s->Symbol))) & (0 - (UInt32)num);
      s += num;
      p->MinContext = mc;

      do
      {
        const unsigned sym0 = s[0].Symbol;
        const unsigned sym1 = s[1].Symbol;
        s += 2;
        hiCnt += (s[-2].Freq & (UInt32)(MASK(sym0)));
        hiCnt += (s[-1].Freq & (UInt32)(MASK(sym1)));
      }
      while (--num2);
    }
    
    see = Ppmd8_MakeEscFreq(p, numMasked, &freqSum);
    freqSum += hiCnt;
    freqSum2 = freqSum;
    PPMD8_CORRECT_SUM_RANGE(R, freqSum2)


    count = RC_GetThreshold(freqSum2);
    
    if (count < hiCnt)
    {
      Byte sym;
      // Ppmd_See_UPDATE(see) // new (see->Summ) value can overflow over 16-bits in some rare cases
      s = Ppmd8_STATSB(base, p->MinContext);
      hiCnt = count;

      
      {
        for (;;)
        {
          count -= s->Freq & (UInt32)(MASK((s)->Symbol)); s++; if ((Int32)count < 0) break;
          // count -= s->Freq & (UInt32)(MASK((s)->Symbol)); s++; if ((Int32)count < 0) break;
        }
      }
      s--;
      RC_DecodeFinal((hiCnt - count) - s->Freq, s->Freq)

      // new (see->Summ) value can overflow over 16-bits in some rare cases
      Ppmd_See_UPDATE(see)
      p->FoundState = s;
      sym = s->Symbol;
      Ppmd8_Update2(p);
      return sym;
    }

    if (count >= freqSum2)
      return PPMD8_SYM_ERROR;
    
    RC_Decode(hiCnt, freqSum2 - hiCnt)
    
    // We increase (see->Summ) for sum of Freqs of all non_Masked symbols.
    // new (see->Summ) value can overflow over 16-bits in some rare cases
    see->Summ = (UInt16)(see->Summ + freqSum);
    
    s = Ppmd8_STATSB(base, p->MinContext);
    s2 = s + p->MinContext->NumStats + 1;
    do
    {
      MASK0(s->Symbol);
      s++;
    }
    while (s != s2);
  }
}

#undef kTop
#undef kBot
#undef READ_BYTE
#undef RC_NORM_BASE
#undef RC_NORM_1
#undef RC_NORM
#undef RC_NORM_LOCAL
#undef RC_NORM_REMOTE
#undef R
#undef RC_Decode
#undef RC_DecodeFinal
#undef RC_GetThreshold
#undef CTX
#undef SUCCESSOR
#undef MASK
#undef MASK0

// ---------------------------------------------------------------------------
// Memory and byte-stream adapters for the embedded PPMd core.
// ---------------------------------------------------------------------------
static void *ppmd_std_alloc(ISzAllocPtr, size_t size) { return std::malloc(size); }
static void ppmd_std_free(ISzAllocPtr, void *p) { std::free(p); }
static const ISzAlloc PPMD_STD_ALLOC{ppmd_std_alloc, ppmd_std_free};

struct PpmdVecOut {
    IByteOut_ vt;
    std::vector<Byte> *v;
};

static void ppmd_vec_write(IByteOutPtr p, Byte b) {
    PpmdVecOut *self = (PpmdVecOut *)(void *)p;
    self->v->push_back(b);
}

struct PpmdMemIn {
    IByteIn_ vt;
    const Byte *data;
    size_t len;
    size_t pos;
    size_t overread;
    bool eof_error;
};

static constexpr size_t PPMD_MAX_OVERREAD_BYTES = 0;

static Byte ppmd_mem_read(IByteInPtr p) {
    PpmdMemIn *self = (PpmdMemIn *)(void *)p;
    if (self->pos < self->len) return self->data[self->pos++];
    ++self->overread;
    if (self->overread > PPMD_MAX_OVERREAD_BYTES) self->eof_error = true;
    return 0;
}

[[maybe_unused]] static constexpr uint32_t MAGIC = 0x455a4c50u; // "EZLP"
static constexpr uint8_t FORMAT_VERSION = 4;
static constexpr unsigned PPMD_ORDER = 17;

static constexpr uint8_t METHOD_PPM = 0;
static constexpr uint8_t METHOD_STORE = 1;
static constexpr uint8_t METHOD_RLE = 2;
static constexpr uint8_t METHOD_PPM_E8E9 = 3;
static constexpr uint8_t METHOD_LZ = 4;
static constexpr uint8_t METHOD_HYBRID = 5;
static constexpr uint8_t METHOD_LZ_E8E9 = 6;
static constexpr uint8_t METHOD_SUBWORD_PPM = 7;
static constexpr uint8_t METHOD_U16RASTER = 8;
static constexpr uint8_t METHOD_ZIPRECOMP = 9;
static constexpr uint8_t METHOD_COLUMNAR = 10;
static constexpr uint8_t METHOD_PPM_WARM = 11;
static constexpr uint8_t METHOD_QRECORD = 12;
static constexpr uint8_t METHOD_RASTER2D = 13;
static constexpr uint8_t METHOD_VARREC = 14;
static constexpr uint8_t METHOD_BWT = 15;

static constexpr uint64_t LZP_ENTROPY_MAX_EXPANSION_RATIO = 65536;

static inline bool entropy_block_geometry_valid(uint32_t raw_len, uint32_t comp_len) noexcept {
    const uint64_t scaled = (uint64_t)comp_len * LZP_ENTROPY_MAX_EXPANSION_RATIO;
    return (uint64_t)raw_len <= std::max<uint64_t>(65536, scaled + 65536);
}

static inline bool compressed_block_geometry_valid(uint32_t raw_len, size_t comp_len) noexcept {
    if (comp_len > 0xffffffffULL) return true;
    return entropy_block_geometry_valid(raw_len, (uint32_t)comp_len);
}

struct EncodedBlock {
    uint8_t method;
    std::vector<uint8_t> payload;
};

static inline uint32_t ppmd_memory_for(uint32_t raw_len) noexcept {
    // PPMd's exact suffix-context arena needs substantial headroom. Scaling
    // with block size avoids wasting arena memory on tiny files while keeping
    // enough exact contexts for multi-megabyte blocks; the cap bounds worst-case
    // memory use for very large single-threaded blocks.
    uint64_t need = (uint64_t)raw_len * 64u;
    if (need < (4u << 20)) need = 4u << 20;
    if (need > (256u << 20)) need = 256u << 20;
    return (uint32_t)need;
}

// ---------------------------------------------------------------------------
// General byte-run layer. The wire format is deliberately simple and fully
// general: literal chunks (1..128 bytes), short runs (4..130 bytes), and long
// runs with a canonical ULEB128 length. It is selected only when its exact
// encoded size beats both PPM and stored output, so ordinary inputs pay only
// the cheap linear estimate pass and never expand.
// ---------------------------------------------------------------------------
static inline unsigned uleb128_size_u32(uint32_t v) noexcept {
    unsigned n = 1;
    while (v >= 128) {
        v >>= 7;
        ++n;
    }
    return n;
}

static inline void write_uleb128_u32(std::vector<uint8_t> &out, uint32_t v) {
    while (v >= 128) {
        out.push_back((uint8_t)((v & 0x7f) | 0x80));
        v >>= 7;
    }
    out.push_back((uint8_t)v);
}

// Return the first offset at or after pos where in[pos] differs from b.
// The NEON wide path keeps the common no-run scan and long-run measurement
// inexpensive; the scalar tail is the portable exact fallback.
static inline uint32_t count_same_forward(const uint8_t *in, uint32_t len,
                                          uint32_t pos, uint8_t b) noexcept {
    size_t j = pos;
    const size_t n = len;
#if LZPFINAL_HAVE_NEON
    const uint8x16_t vb = vdupq_n_u8(b);
    while (j + 16 <= n) {
        const uint8x16_t eq = vceqq_u8(vld1q_u8(in + j), vb);
        if (vminvq_u8(eq) != 0xff) break;
        j += 16;
    }
#endif
    while (j < n && in[j] == b) ++j;
    return (uint32_t)j;
}

// Invoke fn(start, length) for every run of length >= 4, in input order.
// Runs shorter than four bytes are left to the caller's literal spans.
template <typename RunFn>
static inline void scan_byte_runs(const uint8_t *in, uint32_t len, RunFn &&fn) {
    size_t i = 0;
    const size_t n = len;
    while (i + 4 <= n) {
        bool found = false;
#if LZPFINAL_HAVE_NEON
        // Test sixteen candidate run starts per iteration. A candidate is a
        // position whose next four bytes are identical; candidates are dense
        // inside long runs, but the first one in ascending order is the run start.
        while (i + 19 <= n) {
            const uint8x16_t a0 = vld1q_u8(in + i);
            const uint8x16_t a1 = vld1q_u8(in + i + 1);
            const uint8x16_t a2 = vld1q_u8(in + i + 2);
            const uint8x16_t a3 = vld1q_u8(in + i + 3);
            const uint8x16_t e01 = vceqq_u8(a0, a1);
            const uint8x16_t e12 = vceqq_u8(a1, a2);
            const uint8x16_t e23 = vceqq_u8(a2, a3);
            const uint8x16_t eq = vandq_u8(vandq_u8(e01, e12), e23);
            if (vmaxvq_u8(eq) == 0) {
                i += 16;
                continue;
            }
            uint8_t lanes[16];
            vst1q_u8(lanes, eq);
            unsigned lane = 0;
            while (lane < 16 && lanes[lane] == 0) ++lane;
            if (lane == 16) {
                i += 16;
                continue;
            }
            i += lane;
            found = true;
            break;
        }
#endif
        if (!found) {
            while (i + 4 <= n) {
                if (in[i] == in[i + 1] && in[i] == in[i + 2] && in[i] == in[i + 3]) {
                    found = true;
                    break;
                }
                ++i;
            }
        }
        if (!found) break;

        const uint8_t b = in[i];
        const uint32_t end = count_same_forward(in, len, (uint32_t)i + 4, b);
        const uint32_t start = (uint32_t)i;
        fn(start, end - start);
        i = end;
    }
}

// Keep even a perfect run below the decoder's archive-wide expansion policy.
// Splitting at 256 KiB costs only a few bytes per chunk while preserving very
// high compression for uniform data; unlimited ULEB runs would otherwise let
// the encoder emit archives its own decoder rejects as implausibly small.
static constexpr uint32_t RLE_MAX_LONG_RUN = 262144;

static inline uint32_t rle_next_chunk(uint32_t run) noexcept {
    uint32_t chunk = std::min<uint32_t>(run, RLE_MAX_LONG_RUN);
    const uint32_t tail = run - chunk;
    if (tail && tail < 4) chunk -= 4 - tail;
    return chunk;
}

static inline size_t rle_run_encoded_size(uint32_t run) noexcept {
    size_t total = 0;
    while (run) {
        const uint32_t chunk = rle_next_chunk(run);
        total += (chunk <= 130) ? 2 : (2 + uleb128_size_u32(chunk));
        run -= chunk;
    }
    return total;
}

static size_t rle_encoded_size(const uint8_t *in, uint32_t len) noexcept {
    size_t total = 0;
    uint32_t literal_begin = 0;
    scan_byte_runs(in, len, [&](uint32_t start, uint32_t run) {
        const size_t literals = (size_t)(start - literal_begin);
        total += literals + (literals + 127) / 128;
        total += rle_run_encoded_size(run);
        literal_begin = start + run;
    });
    const size_t literals = (size_t)(len - literal_begin);
    total += literals + (literals + 127) / 128;
    return total;
}

static inline void rle_emit_literals(std::vector<uint8_t> &out, const uint8_t *in,
                                     uint32_t begin, uint32_t end) {
    while (begin < end) {
        const uint32_t n = std::min<uint32_t>(end - begin, 128);
        out.push_back((uint8_t)(n - 1));
        out.insert(out.end(), in + begin, in + begin + n);
        begin += n;
    }
}

static std::vector<uint8_t> rle_encode(const uint8_t *in, uint32_t len) {
    std::vector<uint8_t> out;
    out.reserve(rle_encoded_size(in, len));
    uint32_t literal_begin = 0;
    scan_byte_runs(in, len, [&](uint32_t start, uint32_t run) {
        rle_emit_literals(out, in, literal_begin, start);
        const uint8_t b = in[start];
        uint32_t remaining = run;
        while (remaining) {
            const uint32_t chunk = rle_next_chunk(remaining);
            if (chunk <= 130) {
                out.push_back((uint8_t)(124 + chunk)); // 128..254 => run length 4..130
                out.push_back(b);
            } else {
                out.push_back(255);
                write_uleb128_u32(out, chunk);
                out.push_back(b);
            }
            remaining -= chunk;
        }
        literal_begin = start + run;
    });
    rle_emit_literals(out, in, literal_begin, len);
    return out;
}

static bool rle_decode(const uint8_t *in, size_t in_len, uint8_t *out, uint32_t raw_len) {
    size_t ip = 0;
    size_t op = 0;
    while (op < raw_len) {
        if (ip >= in_len) return false;
        const uint8_t ctl = in[ip++];
        if (ctl < 128) {
            const size_t n = (size_t)ctl + 1;
            if (n > raw_len - op || n > in_len - ip) return false;
            std::memcpy(out + op, in + ip, n);
            ip += n;
            op += n;
        } else if (ctl < 255) {
            const size_t n = (size_t)ctl - 124;
            if (ip >= in_len || n > raw_len - op) return false;
            std::memset(out + op, in[ip++], n);
            op += n;
        } else {
            uint32_t n = 0;
            unsigned shift = 0;
            for (unsigned byte_index = 0;; ++byte_index) {
                if (ip >= in_len || byte_index == 5) return false;
                const uint8_t x = in[ip++];
                if (byte_index == 4 && x > 0x0f) return false;
                n |= (uint32_t)(x & 0x7f) << shift;
                if ((x & 0x80) == 0) break;
                shift += 7;
            }
            if (ip >= in_len || n == 0 || n > raw_len - op) return false;
            std::memset(out + op, in[ip++], n);
            op += n;
        }
    }
    return op == raw_len && ip == in_len;
}


// ---------------------------------------------------------------------------
// Reversible x86 E8/E9 branch preprocessing.  The scan is intentionally not a
// disassembler: both directions use the same forward byte scan and skip a whole
// five-byte candidate after rewriting it, so the transform is exact for any
// arbitrary byte string.  Positions are block-relative and arithmetic wraps
// modulo 2^32, making addition and subtraction exact inverses.
// ---------------------------------------------------------------------------
static inline void e8e9_transform_in_place(uint8_t *data, uint32_t len, bool inverse) noexcept {
    uint32_t pos = 0;
    while (pos + 5 <= len) {
        const uint8_t op = data[pos];
        if (op == 0xe8 || op == 0xe9) {
            uint32_t v = (uint32_t)data[pos + 1]
                       | ((uint32_t)data[pos + 2] << 8)
                       | ((uint32_t)data[pos + 3] << 16)
                       | ((uint32_t)data[pos + 4] << 24);
            const uint32_t endpoint = pos + 5u;
            v = inverse ? (v - endpoint) : (v + endpoint);
            data[pos + 1] = (uint8_t)v;
            data[pos + 2] = (uint8_t)(v >> 8);
            data[pos + 3] = (uint8_t)(v >> 16);
            data[pos + 4] = (uint8_t)(v >> 24);
            pos += 5;
        } else {
            ++pos;
        }
    }
}


// ---------------------------------------------------------------------------
// Canonical subword pre-transform core (adapted from native/exp_pretransform.cpp).
// ---------------------------------------------------------------------------
static inline uint64_t fnv1a_bytes(const uint8_t *p, size_t n) noexcept {
    uint64_t h = 0xcbf29ce484222325ULL;
    for (size_t i = 0; i < n; ++i) {
        h ^= p[i];
        h *= 0x100000001b3ULL;
    }
    return h;
}

static constexpr int NUM_MODS = 8;

struct DynDict {
    bool active = false;
    bool has_esc = false;
    uint8_t esc_byte = 0;

    std::array<uint8_t, 256> role{};
    std::array<uint8_t, 256> code_idx{};

    std::vector<uint8_t> codes1;
    std::array<std::vector<uint8_t>, NUM_MODS> mod_prefixes; // each size 0 or p2
    std::vector<std::string> dict1;
    std::vector<std::string> dict2;
    size_t p2 = 0;

    struct TokMeta {
        uint8_t first_byte = 0;
        uint8_t last_byte = 0;
        uint8_t last_nl = 0;
        uint8_t nl_col = 0;
        uint8_t len = 0;
        uint32_t stem_hash = 0;
    };
    std::vector<TokMeta> meta1;
    std::vector<TokMeta> meta2;

    void build_tables() {
        role.fill(0);
        code_idx.fill(0);
        p2 = mod_prefixes[0].size();
        if (has_esc) role[esc_byte] = 1;
        for (size_t i = 0; i < codes1.size(); ++i) {
            role[codes1[i]] = 2;
            code_idx[codes1[i]] = (uint8_t)i;
        }
        for (int m = 0; m < NUM_MODS; ++m) {
            for (size_t i = 0; i < mod_prefixes[m].size(); ++i) {
                role[mod_prefixes[m][i]] = (uint8_t)(3 + m);
                code_idx[mod_prefixes[m][i]] = (uint8_t)i;
            }
        }
        auto make_meta = [](const std::string &s) -> TokMeta {
            TokMeta tm;
            if (!s.empty()) {
                tm.first_byte = (uint8_t)s.front();
                tm.last_byte = (uint8_t)s.back();
                tm.len = (uint8_t)std::min<size_t>(s.size(), 255);
                size_t nl = s.rfind('\n');
                if (nl != std::string::npos) {
                    tm.last_nl = 1;
                    tm.nl_col = (uint8_t)std::min<size_t>(s.size() - 1 - nl, 255);
                } else {
                    tm.last_nl = 0;
                    tm.nl_col = tm.len;
                }
                size_t st = 0;
                if (s.size() > 1 && (s[0] == ' ' || s[0] == '_' || s[0] == '.' || s[0] == '(')) st = 1;
                uint64_t h = 0xcbf29ce484222325ULL;
                for (size_t k = st; k < s.size(); ++k) {
                    uint8_t c = (uint8_t)s[k];
                    if (c >= 'A' && c <= 'Z') c += 32;
                    h ^= c;
                    h *= 0x100000001b3ULL;
                }
                tm.stem_hash = (uint32_t)(h ^ (h >> 32));
            }
            return tm;
        };
        meta1.resize(dict1.size());
        for (size_t i = 0; i < dict1.size(); ++i) meta1[i] = make_meta(dict1[i]);
        meta2.resize(dict2.size());
        for (size_t i = 0; i < dict2.size(); ++i) meta2[i] = make_meta(dict2[i]);
    }
};


static void write_varint(std::vector<uint8_t> &buf, uint32_t v) {
    while (v >= 0x80u) {
        buf.push_back((uint8_t)((v & 0x7fu) | 0x80u));
        v >>= 7;
    }
    buf.push_back((uint8_t)v);
}
static bool read_varint(const uint8_t *p, size_t len, size_t &off, uint32_t &out) {
    uint32_t v = 0;
    int shift = 0;
    while (off < len) {
        const uint8_t b = p[off++];
        v |= (uint32_t)(b & 0x7fu) << shift;
        if ((b & 0x80u) == 0) { out = v; return true; }
        shift += 7;
        if (shift > 28) return false;
    }
    return false;
}

static std::vector<uint8_t> serialize_dict(const DynDict &d) {
    std::vector<uint8_t> buf;
    buf.reserve(4096);
    buf.push_back(d.has_esc ? 1 : 0);
    buf.push_back(d.esc_byte);
    buf.push_back((uint8_t)d.codes1.size());
    buf.push_back((uint8_t)d.p2);
    uint8_t mod_mask = 0;
    for (int m = 0; m < NUM_MODS; ++m) {
        if (!d.mod_prefixes[m].empty()) mod_mask |= (uint8_t)(1u << m);
    }
    buf.push_back(mod_mask);
    for (uint8_t c : d.codes1) buf.push_back(c);
    for (int m = 0; m < NUM_MODS; ++m) {
        for (uint8_t p : d.mod_prefixes[m]) buf.push_back(p);
    }
    write_varint(buf, (uint32_t)d.dict2.size());

    auto write_columnar = [&](const std::vector<std::string> &vec) {
        std::vector<uint8_t> lcps;
        std::vector<uint8_t> slens;
        std::vector<uint8_t> chars;
        lcps.reserve(vec.size());
        slens.reserve(vec.size());
        chars.reserve(vec.size() * 5);
        std::string prev;
        for (const auto &s : vec) {
            size_t lcp = 0;
            size_t m = std::min<size_t>({prev.size(), s.size(), 255});
            while (lcp < m && prev[lcp] == s[lcp]) ++lcp;
            lcps.push_back((uint8_t)lcp);
            write_varint(slens, (uint32_t)(s.size() - lcp));
            chars.insert(chars.end(), s.begin() + lcp, s.end());
            prev = s;
        }
        buf.insert(buf.end(), lcps.begin(), lcps.end());
        buf.insert(buf.end(), slens.begin(), slens.end());
        buf.insert(buf.end(), chars.begin(), chars.end());
    };
    write_columnar(d.dict1);
    write_columnar(d.dict2);
    return buf;
}

static bool deserialize_dict(const uint8_t *p, size_t len, DynDict &d) {
    if (len < 5) return false;
    size_t off = 0;
    d.active = true;
    d.has_esc = (p[off++] != 0);
    d.esc_byte = p[off++];
    uint8_t n1 = p[off++];
    uint8_t p2 = p[off++];
    uint8_t mod_mask = p[off++];
    d.p2 = p2;
    if (off + n1 > len) return false;
    d.codes1.assign(p + off, p + off + n1); off += n1;
    for (int m = 0; m < NUM_MODS; ++m) {
        d.mod_prefixes[m].clear();
        if (mod_mask & (1u << m)) {
            if (off + p2 > len) return false;
            d.mod_prefixes[m].assign(p + off, p + off + p2);
            off += p2;
        }
    }
    uint32_t n2 = 0;
    if (!read_varint(p, len, off, n2)) return false;
    if (n2 > (uint32_t)p2 * 256u) return false;

    auto read_columnar = [&](std::vector<std::string> &vec, size_t count) -> bool {
        vec.clear();
        vec.reserve(count);
        if (off + count > len) return false;
        const uint8_t *lcps = p + off;
        off += count;
        std::vector<uint32_t> slens(count);
        for (size_t i = 0; i < count; ++i) {
            if (!read_varint(p, len, off, slens[i])) return false;
        }
        std::string prev;
        for (size_t i = 0; i < count; ++i) {
            uint8_t lcp = lcps[i];
            uint32_t sl = slens[i];
            if (lcp > prev.size() || off + sl > len) return false;
            std::string s;
            s.reserve(lcp + sl);
            s.append(prev.data(), lcp);
            s.append((const char *)(p + off), sl);
            off += sl;
            vec.push_back(s);
            prev = std::move(s);
        }
        return true;
    };
    if (!read_columnar(d.dict1, n1)) return false;
    if (!read_columnar(d.dict2, n2)) return false;
    if (off != len) return false;
    d.build_tables();
    return true;
}


// ---------------------------------------------------------------------------
// Pre-Transform Config & Tokenizers
// ---------------------------------------------------------------------------
enum class XfmMode { None, Subword, SubwordDual, SubwordFold };
enum class CodeOrder { Freq, Alpha, Suffix, ClassFreq, ClassAlpha };

struct XfmConfig {
    XfmMode mode = XfmMode::SubwordFold;
    CodeOrder order1 = CodeOrder::Alpha;
    CodeOrder order2 = CodeOrder::Alpha;
    int max_mods = 5;        // bare, ' ', Cap, ' '+Cap, '_'
    int max_p2 = 4;          // up to 4 prefix blocks (1024 canonical stems -> up to 5120 folded forms!)
    int max_n2 = 1024;
    int min_freq1 = 6;
    int min_freq2 = 6;
    int min_save_2b = 12;
    int reclaim_mode = 2;    // exact 2-pass zero-escape residual byte reclamation
    bool merge_brackets = false;
    uint16_t cm_bits = 1 | 2 | 4 | 8 | 16 | 64 | 256 | 2048 | 8192; // 10591
    int lr_shift = 8;
    int apm_rate = 7;
};

static inline bool is_lower(uint8_t c) noexcept { return c >= 'a' && c <= 'z'; }
static inline bool is_upper(uint8_t c) noexcept { return c >= 'A' && c <= 'Z'; }
static inline bool is_alpha(uint8_t c) noexcept { return is_lower(c) || is_upper(c); }
static inline bool is_digit(uint8_t c) noexcept { return c >= '0' && c <= '9'; }
static inline bool is_alnum(uint8_t c) noexcept { return is_alpha(c) || is_digit(c); }
static inline bool is_wordc(uint8_t c) noexcept { return is_alnum(c) || c == '_'; }

static inline size_t utf8_len(const uint8_t *data, size_t n, size_t i) noexcept {
    uint8_t c = data[i];
    if (c < 0xC2 || c > 0xF4) return 0;
    size_t k = (c < 0xE0) ? 2 : ((c < 0xF0) ? 3 : 4);
    if (i + k > n) return 0;
    for (size_t j = 1; j < k; ++j) {
        if ((data[i + j] & 0xC0) != 0x80) return 0;
    }
    return k;
}

struct Span { uint32_t off; uint16_t len; };

static void tokenize_subword(const uint8_t *data, size_t n, int fold_mods, bool merge_brackets, std::vector<Span> &out) {
    out.clear();
    out.reserve(n / 3 + 64);
    size_t i = 0;
    while (i < n) {
        size_t start = i;
        uint8_t c = data[i];

        // 1. Newline + indentation spaces/tabs
        if (c == '\n') {
            ++i;
            while (i < n && (data[i] == ' ' || data[i] == '\t') && (i - start) < 32) ++i;
            out.push_back({(uint32_t)start, (uint16_t)(i - start)});
            continue;
        }

        // 2. Spaces: space run >= 2, or single leading space attached to next token
        if (c == ' ') {
            if (i + 1 < n && data[i + 1] == ' ') {
                while (i < n && data[i] == ' ' && (i - start) < 32) ++i;
                out.push_back({(uint32_t)start, (uint16_t)(i - start)});
                continue;
            }
            if (i + 1 < n && data[i + 1] != '\n' && data[i + 1] != '\r') {
                ++i;
                c = data[i];
            } else {
                ++i;
                out.push_back({(uint32_t)start, 1});
                continue;
            }
        }

        // 3. Multi-byte UTF-8 sequence
        if (c >= 0xC2 && c <= 0xF4) {
            size_t ulen = utf8_len(data, n, i);
            if (ulen > 0) {
                i += ulen;
                out.push_back({(uint32_t)start, (uint16_t)(i - start)});
                continue;
            }
        }

        // 4. Optional '.' or '(' attached to following stem (in fold mode, when NOT preceded by space)
        if (fold_mods >= 6 && start == i && i + 1 < n) {
            if (c == '.' && is_lower(data[i + 1])) {
                i += 2;
                while (i < n && is_lower(data[i]) && (i - start) < 32) ++i;
                out.push_back({(uint32_t)start, (uint16_t)(i - start)});
                continue;
            }
            if (fold_mods >= 8 && c == '.' && is_upper(data[i + 1]) && i + 2 < n && is_lower(data[i + 2])) {
                i += 2;
                while (i < n && is_lower(data[i]) && (i - start) < 32) ++i;
                out.push_back({(uint32_t)start, (uint16_t)(i - start)});
                continue;
            }
            if (fold_mods >= 7 && c == '(' && is_lower(data[i + 1])) {
                i += 2;
                while (i < n && is_lower(data[i]) && (i - start) < 32) ++i;
                out.push_back({(uint32_t)start, (uint16_t)(i - start)});
                continue;
            }
        }

        // 5. Subwords (CamelCase & snake_case)
        if (is_alpha(c) || c == '_') {
            if (c == '_') {
                ++i;
                while (i < n && data[i] == '_' && (i - start) < 16) ++i;
                if (i < n && is_alpha(data[i])) {
                    bool up = is_upper(data[i]);
                    ++i;
                    if (up && i < n && is_upper(data[i])) {
                        while (i < n && is_upper(data[i]) && (i - start) < 32) {
                            if (i + 1 < n && is_lower(data[i + 1])) break;
                            ++i;
                        }
                    } else {
                        while (i < n && is_lower(data[i]) && (i - start) < 32) ++i;
                    }
                }
            } else if (is_upper(c)) {
                ++i;
                if (i < n && is_upper(data[i])) {
                    while (i < n && is_upper(data[i]) && (i - start) < 32) {
                        if (i + 1 < n && is_lower(data[i + 1])) break;
                        ++i;
                    }
                } else {
                    while (i < n && is_lower(data[i]) && (i - start) < 32) ++i;
                }
            } else {
                ++i;
                while (i < n && is_lower(data[i]) && (i - start) < 32) ++i;
            }
            out.push_back({(uint32_t)start, (uint16_t)(i - start)});
            continue;
        }

        // 6. Numbers
        if (is_digit(c)) {
            ++i;
            while (i < n && is_digit(data[i]) && (i - start) < 16) ++i;
            out.push_back({(uint32_t)start, (uint16_t)(i - start)});
            continue;
        }

        // 7. Punctuation / brackets
        if (c >= 33 && c < 127 && !is_wordc(c)) {
            ++i;
            bool is_bracket = (c == '(' || c == ')' || c == '[' || c == ']' || c == '{' || c == '}');
            if (is_bracket) {
                if (merge_brackets && (c == ')' || c == '(')) {
                    while (i < n && data[i] == c && (i - start) < 4) ++i;
                }
            } else {
                while (i < n && data[i] >= 33 && data[i] < 127 && !is_wordc(data[i]) &&
                       data[i] != '(' && data[i] != ')' && data[i] != '[' && data[i] != ']' &&
                       data[i] != '{' && data[i] != '}' && (i - start) < 4) {
                    ++i;
                }
            }
            out.push_back({(uint32_t)start, (uint16_t)(i - start)});
            continue;
        }

        // 8. Single byte fallback
        ++i;
        out.push_back({(uint32_t)start, (uint16_t)(i - start)});
    }
}

struct StrViewHash {
    size_t operator()(std::string_view sv) const noexcept {
        return (size_t)fnv1a_bytes((const uint8_t *)sv.data(), sv.size());
    }
};

static int token_semantic_class(const std::string &s) {
    if (s.empty()) return 11;
    uint8_t c0 = (uint8_t)s[0];
    if (c0 == '\n') return 0;
    if (c0 == ' ') {
        if (s.size() == 1 || s[1] == ' ') return 1;
        uint8_t c1 = (uint8_t)s[1];
        if (c1 >= 'a' && c1 <= 'z') return 2;
        if (c1 >= 'A' && c1 <= 'Z') return 3;
        if (c1 >= 128) return 4;
        return 5;
    }
    if (c0 >= 'a' && c0 <= 'z') return 6;
    if (c0 >= 'A' && c0 <= 'Z') return 7;
    if (c0 >= 128) return 8;
    if (c0 >= '0' && c0 <= '9') return 9;
    if (c0 == '_') return 10;
    return 11;
}

static void order_tokens(std::vector<std::pair<std::string, uint64_t>> &items, CodeOrder order) {
    if (order == CodeOrder::Freq) {
        std::sort(items.begin(), items.end(), [](const auto &a, const auto &b) {
            if (a.second != b.second) return a.second > b.second;
            return a.first < b.first;
        });
    } else if (order == CodeOrder::Alpha) {
        std::sort(items.begin(), items.end(), [](const auto &a, const auto &b) {
            return a.first < b.first;
        });
    } else if (order == CodeOrder::Suffix) {
        std::sort(items.begin(), items.end(), [](const auto &a, const auto &b) {
            auto ra = a.first.rbegin(), rb = b.first.rbegin();
            while (ra != a.first.rend() && rb != b.first.rend()) {
                if (*ra != *rb) return (uint8_t)*ra < (uint8_t)*rb;
                ++ra; ++rb;
            }
            return a.first.size() < b.first.size();
        });
    } else if (order == CodeOrder::ClassFreq) {
        std::array<uint64_t, 16> cls_freq{};
        for (const auto &it : items) cls_freq[token_semantic_class(it.first)] += it.second;
        std::sort(items.begin(), items.end(), [&](const auto &a, const auto &b) {
            int ca = token_semantic_class(a.first);
            int cb = token_semantic_class(b.first);
            if (ca != cb) {
                if (cls_freq[ca] != cls_freq[cb]) return cls_freq[ca] > cls_freq[cb];
                return ca < cb;
            }
            if (a.second != b.second) return a.second > b.second;
            return a.first < b.first;
        });
    } else {
        std::array<uint64_t, 16> cls_freq{};
        for (const auto &it : items) cls_freq[token_semantic_class(it.first)] += it.second;
        std::sort(items.begin(), items.end(), [&](const auto &a, const auto &b) {
            int ca = token_semantic_class(a.first);
            int cb = token_semantic_class(b.first);
            if (ca != cb) {
                if (cls_freq[ca] != cls_freq[cb]) return cls_freq[ca] > cls_freq[cb];
                return ca < cb;
            }
            return a.first < b.first;
        });
    }
}

// Decompose a span into (modifier 0..5, canonical bare stem) for Fold / Dual modes!
// Returns false if span is not eligible for dict2 folding.
static bool decompose_span(std::string_view sv, XfmMode mode, int &mod, std::string &stem_out) {
    if (sv.size() < 2) return false;
    if (mode == XfmMode::Subword) {
        if (sv.size() < 3) return false;
        mod = 0;
        stem_out.assign(sv.data(), sv.size());
        return true;
    }
    if (mode == XfmMode::SubwordDual) {
        if (sv[0] == ' ' && sv.size() >= 3 && sv[1] != ' ') {
            mod = 1;
            stem_out.assign(sv.data() + 1, sv.size() - 1);
            return true;
        }
        if (sv[0] != ' ' && sv.size() >= 3) {
            mod = 0;
            stem_out.assign(sv.data(), sv.size());
            return true;
        }
        return false;
    }
    // XfmMode::SubwordFold: 6-way universal prefix/case folding!
    auto is_title = [](std::string_view w) -> bool {
        if (w.size() < 2) return false;
        if (!is_upper((uint8_t)w[0])) return false;
        for (size_t i = 1; i < w.size(); ++i) if (!is_lower((uint8_t)w[i])) return false;
        return true;
    };
    auto is_all_lower = [](std::string_view w) -> bool {
        if (w.size() < 2) return false;
        for (size_t i = 0; i < w.size(); ++i) if (!is_lower((uint8_t)w[i])) return false;
        return true;
    };
    if (sv[0] == ' ' && sv.size() >= 3 && sv[1] != ' ') {
        std::string_view w = sv.substr(1);
        if (is_title(w)) {
            mod = 3; // space + Cap
            stem_out.assign(w.data(), w.size());
            stem_out[0] = (char)(stem_out[0] + 32);
            return true;
        }
        mod = 1; // space + bare
        stem_out.assign(w.data(), w.size());
        return true;
    }
    if (sv[0] == '_' && sv.size() >= 3 && is_all_lower(sv.substr(1))) {
        mod = 4; // '_' + lower stem
        stem_out.assign(sv.data() + 1, sv.size() - 1);
        return true;
    }
    if (sv[0] == '.' && sv.size() >= 3) {
        if (is_all_lower(sv.substr(1))) {
            mod = 5; // '.' + lower stem
            stem_out.assign(sv.data() + 1, sv.size() - 1);
            return true;
        }
        if (is_title(sv.substr(1))) {
            mod = 7; // '.' + Cap(stem)
            stem_out.assign(sv.data() + 1, sv.size() - 1);
            stem_out[0] = (char)(stem_out[0] + 32);
            return true;
        }
    }
    if (sv[0] == '(' && sv.size() >= 3 && is_all_lower(sv.substr(1))) {
        mod = 6; // '(' + lower stem
        stem_out.assign(sv.data() + 1, sv.size() - 1);
        return true;
    }
    if (sv[0] != ' ' && sv.size() >= 3) {
        if (is_title(sv)) {
            mod = 2; // Cap
            stem_out.assign(sv.data(), sv.size());
            stem_out[0] = (char)(stem_out[0] + 32);
            return true;
        }
        mod = 0; // bare
        stem_out.assign(sv.data(), sv.size());
        return true;
    }
    return false;
}

static bool build_and_encode_subword(const uint8_t *data, size_t n, const XfmConfig &cfg,
                                     DynDict &dict, std::vector<uint8_t> &xfm_out) {
    std::array<uint64_t, 256> raw_freq{};
    for (size_t i = 0; i < n; ++i) raw_freq[data[i]]++;

    int rare_cnt = 0;
    uint64_t rare_thr = std::max<uint64_t>(4, n / 2000);
    for (int b = 0; b < 256; ++b) if (raw_freq[b] <= rare_thr) ++rare_cnt;
    if (rare_cnt < 16) return false;

    int max_mods = (cfg.mode == XfmMode::Subword) ? 1 : (cfg.mode == XfmMode::SubwordDual ? 2 : std::clamp(cfg.max_mods, 1, NUM_MODS));
    std::vector<Span> spans;
    tokenize_subword(data, n, (cfg.mode == XfmMode::SubwordFold) ? max_mods : 0, cfg.merge_brackets, spans);

    std::unordered_map<std::string_view, uint64_t, StrViewHash> exact_cnt;
    exact_cnt.reserve(std::min<size_t>(spans.size() / 2 + 1024, 200000));
    for (const auto &sp : spans) {
        if (sp.len >= 2) {
            exact_cnt[std::string_view((const char *)(data + sp.off), sp.len)]++;
        }
    }

    // Gather pool of available code bytes grouped cleanly by high nibble
    std::vector<uint8_t> zero_raw;
    for (int b = 0; b < 256; ++b) if (raw_freq[b] == 0) zero_raw.push_back((uint8_t)b);

    // Compute residual literal byte frequencies for reclaim_mode 1 or 2!
    // In reclaim_mode 2 (residual-zero ONLY!), we ONLY reclaim bytes that are 100% covered
    // by multi-byte UTF-8 tokens we guarantee to place into dict1/dict2 -> ZERO escapes!
    std::array<uint64_t, 256> res_freq{};
    for (const auto &sp : spans) {
        bool covered = false;
        if (sp.len >= 2) {
            auto it = exact_cnt.find(std::string_view((const char *)(data + sp.off), sp.len));
            if (it != exact_cnt.end()) {
                uint8_t c0 = data[sp.off];
                bool is_u = (c0 >= 128) || (c0 == ' ' && sp.len >= 3 && data[sp.off + 1] >= 128);
                if (cfg.reclaim_mode == 2) {
                    // Only mark >=3-byte UTF-8 tokens (guaranteed to enter dict1/dict2 -> ZERO escapes!)
                    if (is_u && sp.len >= 3 && it->second >= 2) covered = true;
                } else if (cfg.reclaim_mode == 1) {
                    if (it->second >= (uint64_t)(is_u ? 4 : cfg.min_freq2)) covered = true;
                }
            }
        }
        if (!covered) {
            for (size_t k = 0; k < sp.len; ++k) res_freq[data[sp.off + k]]++;
        }
    }

    std::vector<uint8_t> pool;
    dict.has_esc = false;
    dict.esc_byte = 0;

    if (cfg.reclaim_mode == 0) {
        pool = zero_raw;
    } else if (cfg.reclaim_mode == 2) {
        // Reclaim ALL bytes with res_freq == 0 (raw_freq == 0 OR 100% inside multi-byte UTF-8 tokens!)
        // Keep 1 safety escape byte ONLY if needed (checked after encoding!)
        std::vector<uint8_t> zero_res;
        for (int b = 0; b < 256; ++b) if (res_freq[b] == 0) zero_res.push_back((uint8_t)b);
        if (!zero_res.empty()) {
            // Keep 1 zero_raw byte as safety ESC in case a rare UTF-8 token misses dict2 cap
            if (!zero_raw.empty()) {
                std::array<int, 16> nc{};
                for (uint8_t b : zero_res) nc[b >> 4]++;
                int epos = 0;
                for (size_t i = 1; i < zero_raw.size(); ++i) {
                    if (nc[zero_raw[i] >> 4] < nc[zero_raw[epos] >> 4]) epos = (int)i;
                }
                dict.has_esc = true;
                dict.esc_byte = zero_raw[epos];
                for (uint8_t b : zero_res) if (b != dict.esc_byte) pool.push_back(b);
            } else {
                pool = zero_res;
            }
        }
    } else {
        // reclaim_mode == 1: rare bytes <= n / 20000
        uint64_t max_res = std::max<uint64_t>(2, n / 20000);
        if (!zero_raw.empty()) {
            dict.has_esc = true;
            dict.esc_byte = zero_raw.back();
            for (size_t i = 0; i + 1 < zero_raw.size(); ++i) pool.push_back(zero_raw[i]);
            for (int b = 0; b < 256 && pool.size() < 180; ++b) {
                if (raw_freq[b] > 0 && res_freq[b] <= max_res) pool.push_back((uint8_t)b);
            }
        }
    }

    if (pool.size() < 16) {
        // Fallback for dense files with a few ultra-rare bytes
        std::vector<int> by_f(256);
        std::iota(by_f.begin(), by_f.end(), 0);
        std::stable_sort(by_f.begin(), by_f.end(), [&](int a, int b) { return raw_freq[a] < raw_freq[b]; });
        uint64_t max_rare = std::max<uint64_t>(4, n / 5000);
        if (raw_freq[by_f[0]] <= max_rare) {
            pool.clear();
            dict.has_esc = true;
            dict.esc_byte = (uint8_t)by_f[0];
            for (int i = 1; i < 256 && pool.size() < 96; ++i) {
                if (raw_freq[by_f[i]] <= max_rare) pool.push_back((uint8_t)by_f[i]);
                else break;
            }
        }
    }

    // Group pool by high nibble (fullest high-nibble blocks first)
    std::array<std::vector<uint8_t>, 16> by_nib;
    for (uint8_t b : pool) by_nib[b >> 4].push_back(b);
    std::vector<int> nib_order(16);
    std::iota(nib_order.begin(), nib_order.end(), 0);
    std::stable_sort(nib_order.begin(), nib_order.end(), [&](int a, int b) {
        return by_nib[a].size() > by_nib[b].size();
    });
    std::vector<uint8_t> ordered;
    ordered.reserve(pool.size());
    for (int nib : nib_order) {
        for (uint8_t b : by_nib[nib]) ordered.push_back(b);
    }
    int avail = (int)ordered.size();
    if (avail < 8) return false;

    // 1. Score all exact spans for dict1 (1-byte tokens)
    int eff_mf1 = (n < 131072) ? std::max(cfg.min_freq1, 10) : cfg.min_freq1;
    int eff_c1_mult = (n < 131072) ? 6 : 3;
    int eff_c1_bias = (n < 131072) ? 28 : 12;
    struct Cand1 { std::string s; uint64_t freq; int64_t score; };
    std::vector<Cand1> cands1;
    cands1.reserve(exact_cnt.size());
    for (const auto &kv : exact_cnt) {
        int64_t f = (int64_t)kv.second;
        int64_t len = (int64_t)kv.first.size();
        if (f < eff_mf1) continue;
        int64_t sc = f * (len - 1) - (eff_c1_mult * len + eff_c1_bias);
        if (sc > 0) cands1.push_back({std::string(kv.first), kv.second, sc});
    }
    std::sort(cands1.begin(), cands1.end(), [](const Cand1 &a, const Cand1 &b) {
        if (a.score != b.score) return a.score > b.score;
        return a.s < b.s;
    });

    // Determine active modifiers and p2 adaptively!
    int eff_max_p2 = (n < 65536) ? 0 : cfg.max_p2;
    int tent_p2 = (cfg.max_n2 > 0 && eff_max_p2 > 0)
        ? std::min(eff_max_p2, std::max(1, (avail - 64) / std::max(1, max_mods)))
        : 0;
    if (avail < 64 && tent_p2 > 0) tent_p2 = std::min(eff_max_p2, std::max(0, (avail - 16) / max_mods));

    int tent_n1 = std::max(8, avail - tent_p2 * max_mods);
    std::unordered_map<std::string_view, int32_t, StrViewHash> tent_d1;
    tent_d1.reserve((size_t)tent_n1 * 2 + 16);
    for (size_t i = 0; i < cands1.size() && (int)i < tent_n1; ++i) {
        tent_d1.emplace(cands1[i].s, (int32_t)i);
    }

    // Aggregate stems across all modifiers (excluding tokens already in tent_d1)
    struct StemStats { std::array<uint64_t, NUM_MODS> f{}; };
    std::unordered_map<std::string, StemStats> stems;
    stems.reserve(exact_cnt.size() / 2 + 64);
    std::string tmp_stem;
    for (const auto &kv : exact_cnt) {
        if (tent_d1.count(kv.first)) continue;
        int m = 0;
        if (decompose_span(kv.first, cfg.mode, m, tmp_stem) && m < max_mods) {
            stems[tmp_stem].f[m] += kv.second;
        }
    }

    // Decide which modifiers 1..max_mods-1 are worth spending p2 prefix bytes on!
    std::array<bool, NUM_MODS> mod_active{};
    mod_active[0] = (tent_p2 > 0);
    if (tent_p2 > 0 && max_mods > 1) {
        std::array<int64_t, NUM_MODS> mod_sav{};
        for (const auto &kv : stems) {
            int64_t len = (int64_t)kv.first.size();
            for (int m = 1; m < max_mods; ++m) {
                uint64_t f = kv.second.f[m];
                if (f == 0) continue;
                int64_t orig_len = len + ((m != 0 && m != 2) ? 1 : 0);
                if (orig_len >= 3) mod_sav[m] += (int64_t)f * (orig_len - 2);
            }
        }
        int64_t marginal_1b = 0;
        for (int k = 0; k < tent_p2 && (size_t)(tent_n1 + k) < cands1.size(); ++k) {
            marginal_1b += (int64_t)cands1[tent_n1 + k].freq;
        }
        for (int m = 1; m < max_mods; ++m) {
            if (mod_sav[m] > std::max<int64_t>(200, marginal_1b)) {
                mod_active[m] = true;
            }
        }
    }

    int num_active_mods = 0;
    for (int m = 0; m < NUM_MODS; ++m) if (mod_active[m]) ++num_active_mods;

    // Helper to build top2 given exact excluded dict1 set!
    auto build_top2 = [&](const std::unordered_map<std::string_view, int32_t, StrViewHash> &excl_d1,
                          size_t max_n2_cap) -> std::vector<std::pair<std::string, uint64_t>> {
        std::unordered_map<std::string, StemStats> st;
        st.reserve(exact_cnt.size() / 2 + 64);
        for (const auto &kv : exact_cnt) {
            if (excl_d1.count(kv.first)) continue;
            int m = 0;
            if (decompose_span(kv.first, cfg.mode, m, tmp_stem) && m < max_mods && mod_active[m]) {
                st[tmp_stem].f[m] += kv.second;
            }
        }
        struct Cand2 { std::string s; uint64_t uses; int64_t score; bool must_utf8; };
        std::vector<Cand2> c2;
        c2.reserve(st.size());
        for (const auto &kv : st) {
            int64_t len = (int64_t)kv.first.size();
            uint64_t uses = 0;
            int64_t gross = 0;
            for (int m = 0; m < NUM_MODS; ++m) {
                if (!mod_active[m]) continue;
                uint64_t f = kv.second.f[m];
                if (f == 0) continue;
                int64_t orig_len = len + ((m != 0 && m != 2) ? 1 : 0);
                if (orig_len >= 3) {
                    uses += f;
                    gross += (int64_t)f * (orig_len - 2);
                }
            }
            bool is_u = ((uint8_t)kv.first[0] >= 128);
            bool must_u = (cfg.reclaim_mode == 2 && is_u && uses >= 2);
            int64_t sc = gross - (3 * len + cfg.min_save_2b);
            if (must_u || ((int64_t)uses >= cfg.min_freq2 && sc > 0)) {
                c2.push_back({kv.first, uses, sc, must_u});
            }
        }
        std::sort(c2.begin(), c2.end(), [](const Cand2 &a, const Cand2 &b) {
            if (a.must_utf8 != b.must_utf8) return a.must_utf8 > b.must_utf8;
            if (a.score != b.score) return a.score > b.score;
            return a.s < b.s;
        });
        std::vector<std::pair<std::string, uint64_t>> res;
        res.reserve(std::min(c2.size(), max_n2_cap));
        for (size_t i = 0; i < c2.size() && res.size() < max_n2_cap; ++i) {
            res.push_back({std::move(c2[i].s), c2[i].uses});
        }
        return res;
    };

    size_t max_n2 = (tent_p2 > 0) ? std::min<size_t>((size_t)cfg.max_n2, (size_t)tent_p2 * 256u) : 0;
    auto top2 = build_top2(tent_d1, max_n2);

    // Exact p2 needed and exact n1 budget!
    size_t real_p2 = (top2.size() + 255) / 256;
    if (real_p2 == 0) {
        for (int m = 0; m < NUM_MODS; ++m) mod_active[m] = false;
        num_active_mods = 0;
    }
    size_t used_prefix_bytes = real_p2 * (size_t)num_active_mods;
    size_t max_n1 = (avail > (int)used_prefix_bytes) ? (size_t)(avail - used_prefix_bytes) : 0;

    // Recompute top1 up to max_n1 and rebuild top2 excluding final top1 (ZERO dict1/dict2 duplication!)
    std::vector<std::pair<std::string, uint64_t>> top1;
    top1.reserve(std::min(cands1.size(), max_n1));
    std::unordered_map<std::string_view, int32_t, StrViewHash> final_d1;
    final_d1.reserve(max_n1 * 2 + 16);
    for (size_t i = 0; i < cands1.size() && top1.size() < max_n1; ++i) {
        top1.push_back({cands1[i].s, cands1[i].freq});
        final_d1.emplace(cands1[i].s, (int32_t)i);
    }
    if (real_p2 > 0) {
        top2 = build_top2(final_d1, std::min<size_t>((size_t)cfg.max_n2, real_p2 * 256u));
        real_p2 = (top2.size() + 255) / 256;
        if (real_p2 == 0) {
            for (int m = 0; m < NUM_MODS; ++m) mod_active[m] = false;
            num_active_mods = 0;
        }
    }

    // Assign prefix bytes from fullest high-nibble block(s), and codes1 from remaining!
    for (int m = 0; m < NUM_MODS; ++m) dict.mod_prefixes[m].clear();
    size_t cursor = 0;
    for (int m = 0; m < NUM_MODS; ++m) {
        if (mod_active[m]) {
            dict.mod_prefixes[m].assign(ordered.begin() + cursor, ordered.begin() + cursor + real_p2);
            cursor += real_p2;
        }
    }
    dict.codes1.assign(ordered.begin() + cursor, ordered.end());

    // Pass B (Exact Zero-Escape Residual Reclamation!):
    // Check EXACT residual literal frequencies under (top1, top2); any byte b with actual_res[b] == 0
    // not yet in used code bytes can be added to dict.codes1 with ZERO escapes (monotonicity guarantee)!
    if (cfg.reclaim_mode == 2 && top1.size() < cands1.size()) {
        std::array<uint8_t, 256> used_byte{};
        if (dict.has_esc) used_byte[dict.esc_byte] = 1;
        for (int m = 0; m < NUM_MODS; ++m) for (uint8_t b : dict.mod_prefixes[m]) used_byte[b] = 1;
        for (uint8_t b : dict.codes1) used_byte[b] = 1;

        std::unordered_map<std::string_view, int, StrViewHash> t2_set;
        t2_set.reserve(top2.size() * 2 + 16);
        for (const auto &kv : top2) t2_set.emplace(kv.first, 1);

        std::array<uint64_t, 256> exact_res{};
        for (const auto &sp : spans) {
            std::string_view sv((const char *)(data + sp.off), sp.len);
            if (sp.len >= 2 && final_d1.count(sv)) continue;
            if (sp.len >= 3 && real_p2 > 0) {
                int m = 0;
                if (decompose_span(sv, cfg.mode, m, tmp_stem) && m < max_mods && mod_active[m] && t2_set.count(tmp_stem)) {
                    continue;
                }
            }
            for (size_t k = 0; k < sp.len; ++k) exact_res[data[sp.off + k]]++;
        }
        std::vector<uint8_t> extra_free;
        for (int b = 0; b < 256; ++b) {
            if (!used_byte[b] && exact_res[b] == 0) extra_free.push_back((uint8_t)b);
        }
        if (!extra_free.empty()) {
            // Merge extra_free into dict.codes1 and re-group codes1 by high nibble!
            for (uint8_t b : extra_free) dict.codes1.push_back(b);
            std::array<std::vector<uint8_t>, 16> cb;
            for (uint8_t b : dict.codes1) cb[b >> 4].push_back(b);
            std::vector<int> co(16);
            std::iota(co.begin(), co.end(), 0);
            std::stable_sort(co.begin(), co.end(), [&](int a, int b) { return cb[a].size() > cb[b].size(); });
            dict.codes1.clear();
            for (int nib : co) for (uint8_t b : cb[nib]) dict.codes1.push_back(b);
            // Pull additional tokens into top1 (never removing from top2 so exact_res stays 0!)
            for (size_t i = top1.size(); i < cands1.size() && top1.size() < dict.codes1.size(); ++i) {
                if (!final_d1.count(cands1[i].s)) {
                    top1.push_back({cands1[i].s, cands1[i].freq});
                    final_d1.emplace(cands1[i].s, (int32_t)top1.size());
                }
            }
        }
    }

    order_tokens(top1, cfg.order1);
    order_tokens(top2, cfg.order2);

    dict.codes1.resize(top1.size());
    dict.dict1.clear();
    dict.dict1.reserve(top1.size());
    for (auto &kv : top1) dict.dict1.push_back(std::move(kv.first));
    dict.dict2.clear();
    dict.dict2.reserve(top2.size());
    for (auto &kv : top2) dict.dict2.push_back(std::move(kv.first));
    dict.active = true;
    dict.build_tables();

    std::unordered_map<std::string_view, uint8_t, StrViewHash> lut1;
    lut1.reserve(dict.dict1.size() * 2 + 16);
    for (size_t i = 0; i < dict.dict1.size(); ++i) lut1.emplace(dict.dict1[i], dict.codes1[i]);

    std::unordered_map<std::string_view, uint32_t, StrViewHash> lut2;
    lut2.reserve(dict.dict2.size() * 2 + 16);
    for (size_t i = 0; i < dict.dict2.size(); ++i) lut2.emplace(dict.dict2[i], (uint32_t)i);

    xfm_out.clear();
    xfm_out.reserve(n / 2 + 1024);
    uint64_t actual_escapes = 0;

    for (const auto &sp : spans) {
        std::string_view sv((const char *)(data + sp.off), sp.len);
        if (sp.len >= 2) {
            auto it1 = lut1.find(sv);
            if (it1 != lut1.end()) {
                xfm_out.push_back(it1->second);
                continue;
            }
            if (sp.len >= 3 && real_p2 > 0) {
                int m = 0;
                if (decompose_span(sv, cfg.mode, m, tmp_stem) && mod_active[m]) {
                    auto it2 = lut2.find(tmp_stem);
                    if (it2 != lut2.end()) {
                        uint32_t id = it2->second;
                        xfm_out.push_back(dict.mod_prefixes[m][id >> 8]);
                        xfm_out.push_back((uint8_t)(id & 0xFF));
                        continue;
                    }
                }
            }
        }
        for (size_t k = 0; k < sp.len; ++k) {
            uint8_t b = data[sp.off + k];
            if (dict.role[b] != 0) {
                if (!dict.has_esc) return false;
                xfm_out.push_back(dict.esc_byte);
                ++actual_escapes;
            }
            xfm_out.push_back(b);
        }
    }

    if (dict.has_esc && actual_escapes == 0) {
        dict.has_esc = false;
        dict.esc_byte = 0;
        dict.build_tables();
    }

    return true;
}

// ---------------------------------------------------------------------------
// Ultra-fast Inverse Transform (> 500 MB/s!)
// ---------------------------------------------------------------------------
static bool inverse_transform(const uint8_t *xfm, size_t xlen, const DynDict &d,
                              std::vector<uint8_t> &raw_out, uint64_t expected_raw) {
    raw_out.clear();
    raw_out.reserve(expected_raw);
    size_t i = 0;
    while (i < xlen) {
        uint8_t b = xfm[i++];
        uint8_t r = d.role[b];
        if (r == 0) {
            raw_out.push_back(b);
        } else if (r == 1) {
            if (i >= xlen) return false;
            raw_out.push_back(xfm[i++]);
        } else if (r == 2) {
            uint8_t id = d.code_idx[b];
            const std::string &s = d.dict1[id];
            raw_out.insert(raw_out.end(), s.begin(), s.end());
        } else {
            int mod = (int)r - 3;
            if (i >= xlen) return false;
            uint8_t b2 = xfm[i++];
            size_t id2 = ((size_t)d.code_idx[b] << 8) | b2;
            if (id2 >= d.dict2.size()) return false;
            if (mod == 1 || mod == 3) raw_out.push_back(' ');
            else if (mod == 4) raw_out.push_back('_');
            else if (mod == 5 || mod == 7) raw_out.push_back('.');
            else if (mod == 6) raw_out.push_back('(');
            const std::string &s = d.dict2[id2];
            size_t pos_before = raw_out.size();
            raw_out.insert(raw_out.end(), s.begin(), s.end());
            if ((mod == 2 || mod == 3 || mod == 7) && !s.empty() && raw_out[pos_before] >= 'a' && raw_out[pos_before] <= 'z') {
                raw_out[pos_before] = (uint8_t)(raw_out[pos_before] - 32);
            }
        }
    }
    return raw_out.size() == expected_raw;
}

[[maybe_unused]] static size_t align_to_token_boundary(const uint8_t *xfm, size_t xlen, size_t target, const DynDict &d) {
    size_t i = 0;
    while (i < target && i < xlen) {
        uint8_t r = d.role[xfm[i]];
        i += (r == 1 || r >= 3) ? 2 : 1;
    }
    return std::min(i, xlen);
}



// ---------------------------------------------------------------------------
// Fast LZ77 binary/container lane.  Literals are stored bytewise (most literals
// in compressed-container input are already high-entropy), while the sparse
// sequence stream uses a bitwise adaptive arithmetic coder.  The format is
// self-contained and exact:
//   flags(1) nmatch(4) token_bytes(4) literal_bytes(4)
//   arithmetic-coded sequence bits, then concatenated literals
// Each sequence is (literal-run length, distance, match length); the final
// literal run is implicit in the archive's known raw block length.
// ---------------------------------------------------------------------------
struct LzToken {
    uint32_t lit;
    uint32_t len;
    uint32_t dist;
};

static inline uint32_t lz_hash4(const uint8_t *p) noexcept {
    uint32_t v;
    std::memcpy(&v, p, 4);
    return (v * 2654435761u) >> 11; // 21 bits
}

static inline uint32_t lz_match_len(const uint8_t *a, const uint8_t *b, const uint8_t *end) noexcept {
    uint32_t n = 0;
    while (b + n + 8 <= end) {
        uint64_t x, y;
        std::memcpy(&x, a + n, 8);
        std::memcpy(&y, b + n, 8);
        const uint64_t z = x ^ y;
        if (z) return n + (uint32_t)(__builtin_ctzll(z) >> 3);
        n += 8;
    }
    while (b + n < end && a[n] == b[n]) ++n;
    return n;
}

static bool low_memory_lz_worth_scanning(const uint8_t *in, uint32_t len) {
    if (len < (256u << 10)) return true;
    constexpr uint32_t PROBES = 8;
    constexpr uint32_t CHUNK = 8192;
    constexpr uint32_t TABLE_BITS = 14;
    constexpr size_t TABLE_SIZE = size_t{1} << TABLE_BITS;
    constexpr size_t TABLE_MASK = TABLE_SIZE - 1;
    constexpr uint32_t WINDOW = 16u << 20;

    std::vector<uint32_t> keys(TABLE_SIZE, 0);
    std::vector<uint32_t> positions(TABLE_SIZE, 0);
    std::vector<uint8_t> occupied(TABLE_SIZE, 0);
    std::vector<uint8_t> covered(PROBES * CHUNK, 0);
    uint32_t covered_bytes = 0;
    uint32_t sampled_bytes = 0;

    for (uint32_t probe = 0; probe < PROBES; ++probe) {
        const uint32_t max_start = len - CHUNK;
        const uint32_t start = (uint32_t)std::min<uint64_t>(max_start, ((uint64_t)len * probe) / PROBES);
        const uint32_t end = start + CHUNK;
        const uint32_t sample_base = probe * CHUNK;
        for (uint32_t pos = start; pos + 4 <= end; ++pos) {
            uint32_t key;
            std::memcpy(&key, in + pos, 4);
            const size_t hash = lz_hash4(in + pos) & TABLE_MASK;
            uint32_t previous = 0;
            bool found = false;
            size_t insert_slot = TABLE_SIZE;
            for (size_t attempt = 0; attempt < 8; ++attempt) {
                const size_t slot = (hash + attempt) & TABLE_MASK;
                if (!occupied[slot]) {
                    if (insert_slot == TABLE_SIZE) insert_slot = slot;
                    break;
                }
                if (keys[slot] == key) {
                    previous = positions[slot];
                    found = true;
                    insert_slot = slot;
                    break;
                }
            }
            if (insert_slot != TABLE_SIZE) {
                occupied[insert_slot] = 1;
                keys[insert_slot] = key;
                positions[insert_slot] = pos;
            }
            if (!found || previous >= pos || pos - previous > WINDOW) continue;
            const uint32_t match = lz_match_len(in + previous, in + pos, in + len);
            if (match >= 32) return true;
            if (match < 8) continue;
            const uint32_t visible = std::min(match, end - pos);
            for (uint32_t index = 0; index < visible; ++index) {
                const uint32_t coverage_index = sample_base + (pos - start) + index;
                if (!covered[coverage_index]) {
                    covered[coverage_index] = 1;
                    ++covered_bytes;
                }
            }
        }
        sampled_bytes += CHUNK;
        if (covered_bytes * 32 >= sampled_bytes) return true;
    }
    return false;
}

static std::vector<LzToken> lz_parse_block(const uint8_t *in, uint32_t len, int chain_limit = 512) {
    constexpr uint32_t MIN_MATCH = 4;
    const int CHAIN_LIMIT = chain_limit;
    constexpr uint32_t WINDOW = 16u << 20;
    std::vector<LzToken> tokens;
    if (len < MIN_MATCH) return tokens;
    tokens.reserve(len / 48 + 16);

    const uint32_t hsize = 1u << 21;
    std::vector<int32_t> head(hsize, -1);
    // Matches older than the LZ window are unreachable.  Keep their chain
    // links in a power-of-two ring instead of allocating four bytes for every
    // input byte.  A slot cannot be overwritten until its position leaves
    // the window, so every candidate accepted below still uses its exact link.
    const uint32_t chain_entries = (uint32_t)std::min<uint64_t>(len, WINDOW);
    std::vector<int32_t> prev(chain_entries, -1);
    int inserted_upto = -1;
    uint32_t parse_reps[4] = {0, 0, 0, 0};
    unsigned parse_nreps = 0;

    auto insert_pos = [&](uint32_t p) {
        if (p + MIN_MATCH <= len) {
            const uint32_t h = lz_hash4(in + p);
            prev[p & (WINDOW - 1)] = head[h];
            head[h] = (int32_t)p;
        }
    };
    auto ensure_inserted = [&](uint32_t upto) {
        while (inserted_upto + 1 < (int)len && (uint32_t)(inserted_upto + 1) <= upto) {
            insert_pos((uint32_t)++inserted_upto);
        }
    };
    auto find_match = [&](uint32_t pos, uint32_t &best_dist) -> uint32_t {
        best_dist = 0;
        if (pos + MIN_MATCH > len) return 0;
        if (pos) ensure_inserted(pos - 1);
        int32_t cand = head[lz_hash4(in + pos)];
        uint32_t best = 0;
        int left = CHAIN_LIMIT;
        while (cand >= 0 && left-- > 0) {
            const uint32_t cp = (uint32_t)cand;
            const uint32_t dist = pos - cp;
            if (dist == 0 || dist > WINDOW) break;
            // The one-byte-ahead rejection test is a cheap exact necessary
            // condition for improving the current best length.
            if (best == 0 || (pos + best < len && in[cp + best] == in[pos + best])) {
                const uint32_t l = lz_match_len(in + cp, in + pos, in + len);
                if (l > best) {
                    best = l;
                    best_dist = dist;
                    if (best >= 256) break;
                }
            }
            cand = prev[cp & (WINDOW - 1)];
        }
        return best >= MIN_MATCH ? best : 0;
    };

    uint32_t pos = 0;
    uint32_t lit_start = 0;
    while (pos < len) {
        uint32_t dist = 0;
        uint32_t ml = find_match(pos, dist);
        // A repeat-distance match is much cheaper to encode than a new full
        // distance, so prefer it even when it is one byte shorter than the
        // hash-chain match.  This mirrors the profitable part of zstd repcode
        // parsing without making the format executable-specific.
        if (pos >= MIN_MATCH) {
            for (unsigned ri = 0; ri < parse_nreps; ++ri) {
                const uint32_t rd = parse_reps[ri];
                if (!rd || rd > pos) continue;
                const uint32_t rl = lz_match_len(in + pos - rd, in + pos, in + len);
                if (rl >= MIN_MATCH && (int)rl + 1 >= (int)ml) {
                    ml = rl;
                    dist = rd;
                }
            }
        }
        if (ml >= MIN_MATCH) {
            // Two-step lazy evaluation with zero length penalty.  In compressed
            // container data this avoids a substantial number of poor aligned
            // four-byte choices while retaining nearly all coverage.
            int bestk = 0;
            uint32_t bestm = ml;
            uint32_t bestd = dist;
            uint32_t bestscore = ml;
            for (int kk = 1; kk <= 2 && pos + (uint32_t)kk < len; ++kk) {
                uint32_t nd = 0;
                const uint32_t nml = find_match(pos + (uint32_t)kk, nd);
                if (nml >= MIN_MATCH && nml > bestscore) {
                    bestscore = nml;
                    bestk = kk;
                    bestm = nml;
                    bestd = nd;
                }
            }
            if (bestk) {
                for (int kk = 0; kk < bestk; ++kk) ensure_inserted(pos + (uint32_t)kk);
                pos += (uint32_t)bestk;
                ml = bestm;
                dist = bestd;
            }
            tokens.push_back(LzToken{pos - lit_start, ml, dist});
            bool was_rep = false;
            for (int ri = 0; ri < (int)parse_nreps; ++ri) {
                if (parse_reps[ri] == dist) {
                    const int hit = ri;
                    while (ri > 0) {
                        parse_reps[ri] = parse_reps[ri - 1];
                        --ri;
                    }
                    (void)hit;
                    parse_reps[0] = dist;
                    was_rep = true;
                    break;
                }
            }
            if (!was_rep) {
                if (parse_nreps < 4) ++parse_nreps;
                for (int ri = (int)parse_nreps - 1; ri > 0; --ri) parse_reps[ri] = parse_reps[ri - 1];
                parse_reps[0] = dist;
            }
            const uint32_t end = pos + ml;
            if (end) ensure_inserted(end - 1);
            pos = end;
            lit_start = pos;
        } else {
            ensure_inserted(pos);
            ++pos;
        }
    }
    return tokens;
}

// Classic bit-plus-carry arithmetic coder used only for the small LZ sequence
// stream.  (Raw literals are memcpy'ed, so this does not bottleneck the lane.)
struct LzBitWriter {
    std::vector<uint8_t> out;
    uint8_t cur = 0;
    unsigned nbits = 0;
    inline void bit(unsigned b) {
        cur = (uint8_t)((cur << 1) | b);
        if (++nbits == 8) {
            out.push_back(cur);
            cur = 0;
            nbits = 0;
        }
    }
    inline void finish() {
        if (nbits) {
            cur = (uint8_t)(cur << (8 - nbits));
            out.push_back(cur);
            cur = 0;
            nbits = 0;
        }
    }
};

struct LzBitReader {
    const uint8_t *p;
    size_t len;
    size_t pos = 0;
    unsigned left = 0;
    uint8_t cur = 0;
    inline unsigned bit() {
        if (!left) {
            cur = pos < len ? p[pos++] : 0;
            left = 8;
        }
        const unsigned b = cur >> 7;
        cur <<= 1;
        --left;
        return b;
    }
};

struct LzArithEnc {
    uint64_t low = 0;
    uint64_t high = 0xffffffffULL;
    uint64_t pending = 0;
    LzBitWriter w;
    inline void bit_out(unsigned b) {
        w.bit(b);
        while (pending) {
            w.bit(!b);
            --pending;
        }
    }
    inline void encode(uint32_t cum, uint32_t freq, uint32_t total) {
        static constexpr uint64_t HALF = 0x80000000ULL;
        static constexpr uint64_t Q1 = 0x40000000ULL;
        static constexpr uint64_t Q3 = 0xC0000000ULL;
        static constexpr uint64_t MASK = 0xffffffffULL;
        const uint64_t range = high - low + 1;
        high = low + (range * (cum + freq)) / total - 1;
        low = low + (range * cum) / total;
        for (;;) {
            if (high < HALF) {
                bit_out(0);
            } else if (low >= HALF) {
                bit_out(1);
                low -= HALF;
                high -= HALF;
            } else if (low >= Q1 && high < Q3) {
                ++pending;
                low -= Q1;
                high -= Q1;
            } else {
                break;
            }
            low = (low << 1) & MASK;
            high = ((high << 1) | 1) & MASK;
        }
    }
    inline void finish() {
        ++pending;
        bit_out(low < 0x40000000ULL ? 0 : 1);
        w.finish();
    }
};

struct LzArithDec {
    uint64_t low = 0;
    uint64_t high = 0xffffffffULL;
    uint64_t value = 0;
    LzBitReader r;
    explicit LzArithDec(const uint8_t *p, size_t len) {
        r.p = p;
        r.len = len;
        for (int i = 0; i < 32; ++i) value = (value << 1) | r.bit();
    }
    inline uint32_t freq(uint32_t total) const {
        const uint64_t range = high - low + 1;
        return (uint32_t)((((value - low) + 1) * total - 1) / range);
    }
    inline void remove(uint32_t cum, uint32_t f, uint32_t total) {
        static constexpr uint64_t HALF = 0x80000000ULL;
        static constexpr uint64_t Q1 = 0x40000000ULL;
        static constexpr uint64_t Q3 = 0xC0000000ULL;
        static constexpr uint64_t MASK = 0xffffffffULL;
        const uint64_t range = high - low + 1;
        high = low + (range * (cum + f)) / total - 1;
        low = low + (range * cum) / total;
        for (;;) {
            if (high < HALF) {
            } else if (low >= HALF) {
                low -= HALF;
                high -= HALF;
                value -= HALF;
            } else if (low >= Q1 && high < Q3) {
                low -= Q1;
                high -= Q1;
                value -= Q1;
            } else {
                break;
            }
            low = (low << 1) & MASK;
            high = ((high << 1) | 1) & MASK;
            value = ((value << 1) | r.bit()) & MASK;
        }
    }
};

struct LzBitModel {
    static constexpr int SHIFT = 4;
    static constexpr size_t TABLE_BITS = 18;
    static constexpr size_t TABLE_SIZE = size_t(1) << TABLE_BITS;
    static constexpr size_t TABLE_MASK = TABLE_SIZE - 1;
    // The sequence coder performs hundreds of thousands of context lookups per
    // block.  A direct open-addressed table avoids the large allocation and
    // pointer-chasing cost of unordered_map while preserving exact per-key
    // probabilities (and therefore the exact bitstream).
    std::vector<uint64_t> keys;
    std::vector<uint16_t> probs;
    bool overflow_mode = false;
    uint16_t overflow_prob = 0;
    LzBitModel() : keys(TABLE_SIZE, 0), probs(TABLE_SIZE, 0) {}
    static inline uint64_t key4(unsigned domain, unsigned a, unsigned b, uint64_t c) noexcept {
        // Collisions are benign to correctness because encoder and decoder use
        // the same deterministic context state; they merely blend statistics.
        uint64_t x = (uint64_t)domain * 0x9e3779b97f4a7c15ULL;
        x ^= (uint64_t)(a + 0x10001u) * 0xc2b2ae3d27d4eb4fULL;
        x ^= (uint64_t)(b + 0x20003u) * 0x165667b19e3779f9ULL;
        x ^= c * 0xd6e8feb86659fd93ULL;
        return x;
    }
    inline uint16_t &ref(uint64_t key) noexcept {
        if (overflow_mode) return overflow_prob;
        const uint64_t stored = key + 1;
        size_t h = (size_t)((key * 0x9e3779b97f4a7c15ULL) >> (64 - TABLE_BITS));
        for (size_t probes = 0; probes < TABLE_SIZE; ++probes) {
            const uint64_t cur = keys[h];
            if (cur == stored) return probs[h];
            if (!cur) {
                keys[h] = stored;
                probs[h] = 0;
                return probs[h];
            }
            h = (h + 1) & TABLE_MASK;
        }
        overflow_mode = true;
        return overflow_prob;
    }
    inline void encode_bit(LzArithEnc &e, uint64_t key, unsigned bit, int shift = SHIFT) {
        uint16_t &pr = ref(key);
        if (!pr) pr = 2048;
        uint32_t p0 = pr;
        if (bit) e.encode(p0, 4096 - p0, 4096);
        else e.encode(0, p0, 4096);
        if (bit) pr = (uint16_t)(pr - (pr >> shift));
        else pr = (uint16_t)(pr + ((4096 - pr) >> shift));
        if (pr < 16) pr = 16;
        if (pr > 4080) pr = 4080;
    }
    inline unsigned decode_bit(LzArithDec &d, uint64_t key, int shift = SHIFT) {
        uint16_t &pr = ref(key);
        if (!pr) pr = 2048;
        const uint32_t p0 = pr;
        const unsigned bit = d.freq(4096) >= p0;
        if (bit) d.remove(p0, 4096 - p0, 4096);
        else d.remove(0, p0, 4096);
        if (bit) pr = (uint16_t)(pr - (pr >> shift));
        else pr = (uint16_t)(pr + ((4096 - pr) >> shift));
        if (pr < 16) pr = 16;
        if (pr > 4080) pr = 4080;
        return bit;
    }
};

static inline unsigned lz_bit_width32(uint32_t v) noexcept {
    return v ? 32u - (unsigned)__builtin_clz(v) : 0u;
}

static inline unsigned lz_qclass(unsigned c) noexcept {
    if (c <= 3) return c;
    return 4u + (c >= 5) + (c >= 7) + (c >= 10) + (c >= 14);
}

enum LzCtxDomain : unsigned {
    LZD_LIT_CLASS = 1, LZD_LIT_LOW = 2,
    LZD_MLEN_CLASS = 3, LZD_MLEN_LOW = 4,
    LZD_DIST_CLASS = 5, LZD_DIST_LOW = 6,
    LZD_REPFLAG = 7, LZD_REPIDX = 8
};

static inline void lz_encode_fixed(LzArithEnc &e, LzBitModel &m, uint32_t v,
                                   unsigned nbits, unsigned domain, unsigned xctx) {
    uint32_t prefix = 1;
    for (int k = (int)nbits - 1; k >= 0; --k) {
        const unsigned bit = (v >> k) & 1u;
        m.encode_bit(e, LzBitModel::key4(domain, xctx, 0, prefix), bit);
        prefix = (prefix << 1) | bit;
    }
}

static inline uint32_t lz_decode_fixed(LzArithDec &d, LzBitModel &m,
                                       unsigned nbits, unsigned domain, unsigned xctx) {
    uint32_t prefix = 1;
    uint32_t v = 0;
    for (unsigned k = 0; k < nbits; ++k) {
        const unsigned bit = m.decode_bit(d, LzBitModel::key4(domain, xctx, 0, prefix));
        v = (v << 1) | bit;
        prefix = (prefix << 1) | bit;
    }
    return v;
}

static inline void lz_encode_logvalue(LzArithEnc &e, LzBitModel &m, uint32_t v,
                                      unsigned class_domain, unsigned low_domain, unsigned xctx) {
    const unsigned cls = lz_bit_width32(v);
    lz_encode_fixed(e, m, cls, 6, class_domain, xctx);
    if (!cls) return;
    const unsigned nlow = cls - 1;
    const uint32_t lowv = v - (1u << nlow);
    uint32_t prefix = 1;
    for (int j = (int)nlow - 1; j >= 0; --j) {
        const unsigned bit = (lowv >> j) & 1u;
        m.encode_bit(e, LzBitModel::key4(low_domain, cls, (unsigned)j, ((uint64_t)xctx << 32) | prefix), bit, 3);
        prefix = (prefix << 1) | bit;
    }
}

static inline uint32_t lz_decode_logvalue(LzArithDec &d, LzBitModel &m,
                                          unsigned class_domain, unsigned low_domain, unsigned xctx) {
    const unsigned cls = lz_decode_fixed(d, m, 6, class_domain, xctx);
    if (!cls) return 0;
    if (cls > 32) return 0xffffffffu;
    const unsigned nlow = cls - 1;
    uint32_t lowv = 0;
    uint32_t prefix = 1;
    for (int j = (int)nlow - 1; j >= 0; --j) {
        const unsigned bit = m.decode_bit(d, LzBitModel::key4(low_domain, cls, (unsigned)j, ((uint64_t)xctx << 32) | prefix), 3);
        lowv = (lowv << 1) | bit;
        prefix = (prefix << 1) | bit;
    }
    return (1u << nlow) + lowv;
}

static inline void lz_update_reps(uint32_t (&reps)[4], unsigned &nreps, uint32_t dist, bool was_rep) {
    if (was_rep) {
        for (unsigned i = 0; i < nreps; ++i) {
            if (reps[i] == dist) {
                while (i) {
                    reps[i] = reps[i - 1];
                    --i;
                }
                reps[0] = dist;
                return;
            }
        }
    }
    if (nreps < 4) ++nreps;
    for (unsigned i = nreps - 1; i; --i) reps[i] = reps[i - 1];
    reps[0] = dist;
}

static void lz_encode_tokens(const std::vector<LzToken> &tokens, std::vector<uint8_t> &out) {
    LzArithEnc enc;
    LzBitModel model;
    uint32_t reps[4] = {0, 0, 0, 0};
    unsigned nreps = 0;
    for (const LzToken &t : tokens) {
        unsigned rep_index = 4;
        for (unsigned i = 0; i < nreps; ++i) {
            if (reps[i] == t.dist) {
                rep_index = i;
                break;
            }
        }
        const bool is_rep = rep_index < 4;
        model.encode_bit(enc, LzBitModel::key4(LZD_REPFLAG, 0, 0, 1), is_rep);
        const uint32_t dv = t.dist - 1;
        const unsigned dcls = lz_bit_width32(dv);
        if (is_rep) {
            lz_encode_fixed(enc, model, rep_index, 2, LZD_REPIDX, 0);
        } else {
            lz_encode_logvalue(enc, model, dv, LZD_DIST_CLASS, LZD_DIST_LOW, 0);
        }

        // Literal-run statistics differ sharply between fresh long-range matches,
        // short repeated structural distances, and repcode matches.  Distance is
        // therefore coded first so both sides can use it as litlen context.
        const unsigned lctx = lz_qclass(dcls) | (is_rep ? 16u : 0u);
        lz_encode_logvalue(enc, model, t.lit, LZD_LIT_CLASS, LZD_LIT_LOW, lctx);
        const unsigned mctx = lz_qclass(dcls) | (is_rep ? 16u : 0u) | (t.lit == 0 ? 32u : 0u);
        lz_encode_logvalue(enc, model, t.len - 4, LZD_MLEN_CLASS, LZD_MLEN_LOW, mctx);
        lz_update_reps(reps, nreps, t.dist, is_rep);
    }
    enc.finish();
    out = std::move(enc.w.out);
}

static bool lz_decode_tokens(const uint8_t *data, size_t len, uint32_t nmatch, std::vector<LzToken> &tokens) {
    tokens.clear();
    tokens.reserve(nmatch);
    LzArithDec dec(data, len);
    LzBitModel model;
    uint32_t reps[4] = {0, 0, 0, 0};
    unsigned nreps = 0;
    for (uint32_t ti = 0; ti < nmatch; ++ti) {
        LzToken t{};
        const bool is_rep = model.decode_bit(dec, LzBitModel::key4(LZD_REPFLAG, 0, 0, 1)) != 0;
        if (is_rep) {
            const uint32_t ri = lz_decode_fixed(dec, model, 2, LZD_REPIDX, 0);
            if (ri >= nreps) return false;
            t.dist = reps[ri];
        } else {
            const uint32_t dv = lz_decode_logvalue(dec, model, LZD_DIST_CLASS, LZD_DIST_LOW, 0);
            if (dv == 0xffffffffu) return false;
            t.dist = dv + 1;
        }
        const uint32_t dv = t.dist - 1;
        const unsigned dcls = lz_bit_width32(dv);
        const unsigned lctx = lz_qclass(dcls) | (is_rep ? 16u : 0u);
        t.lit = lz_decode_logvalue(dec, model, LZD_LIT_CLASS, LZD_LIT_LOW, lctx);
        if (t.lit == 0xffffffffu) return false;
        const unsigned mctx = lz_qclass(dcls) | (is_rep ? 16u : 0u) | (t.lit == 0 ? 32u : 0u);
        const uint32_t mv = lz_decode_logvalue(dec, model, LZD_MLEN_CLASS, LZD_MLEN_LOW, mctx);
        if (mv == 0xffffffffu || mv > (64u << 20)) return false;
        t.len = mv + 4;
        lz_update_reps(reps, nreps, t.dist, is_rep);
        tokens.push_back(t);
    }
    return true;
}

static inline void lz_append_u32(std::vector<uint8_t> &out, uint32_t v) {
    out.push_back((uint8_t)v);
    out.push_back((uint8_t)(v >> 8));
    out.push_back((uint8_t)(v >> 16));
    out.push_back((uint8_t)(v >> 24));
}

static inline uint32_t lz_read_u32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static void lz_split_long_matches(std::vector<LzToken> &tokens) {
    constexpr uint32_t MAX_MATCH_LEN = (64u << 20) + 4;
    std::vector<LzToken> split;
    split.reserve(tokens.size());
    for (const LzToken &token : tokens) {
        uint32_t remaining = token.len;
        bool first = true;
        while (remaining) {
            uint32_t chunk = std::min(MAX_MATCH_LEN, remaining);
            const uint32_t tail = remaining - chunk;
            if (tail && tail < 4) chunk -= 4 - tail;
            split.push_back({first ? token.lit : 0, chunk, token.dist});
            remaining -= chunk;
            first = false;
        }
    }
    tokens = std::move(split);
}

static std::vector<uint8_t> compress_lz_block_chain(const uint8_t *in, uint32_t len, int chain_limit) {
    std::vector<LzToken> tokens = lz_parse_block(in, len, chain_limit);
    lz_split_long_matches(tokens);
    std::vector<uint8_t> token_bits;
    lz_encode_tokens(tokens, token_bits);

    std::vector<uint8_t> literals;
    literals.reserve(len / 2 + 16);
    uint32_t pos = 0;
    for (const LzToken &t : tokens) {
        if (t.lit > len - pos || t.len > len - pos - t.lit || t.dist == 0 || t.dist > pos + t.lit) {
            return std::vector<uint8_t>(in, in + len); // impossible for the internal parser; safe fallback
        }
        literals.insert(literals.end(), in + pos, in + pos + t.lit);
        pos += t.lit + t.len;
    }
    literals.insert(literals.end(), in + pos, in + len);

    std::vector<uint8_t> out;
    out.reserve(13 + token_bits.size() + literals.size());
    out.push_back(0); // flags: literals raw
    lz_append_u32(out, (uint32_t)tokens.size());
    lz_append_u32(out, (uint32_t)token_bits.size());
    lz_append_u32(out, (uint32_t)literals.size());
    out.insert(out.end(), token_bits.begin(), token_bits.end());
    out.insert(out.end(), literals.begin(), literals.end());
    return out;
}

static std::vector<uint8_t> compress_lz_block(const uint8_t *in, uint32_t len) {
    return compress_lz_block_chain(in, len, 512);
}

static bool decompress_lz_block(const uint8_t *in, size_t in_len, uint8_t *out, uint32_t raw_len) {
    if (in_len < 13) return false;
    if (in[0] != 0) return false;
    const uint32_t nmatch = lz_read_u32(in + 1);
    const uint32_t token_len = lz_read_u32(in + 5);
    const uint32_t literal_len = lz_read_u32(in + 9);
    if ((uint64_t)token_len + literal_len + 13 != in_len) return false;
    std::vector<LzToken> tokens;
    if (!lz_decode_tokens(in + 13, token_len, nmatch, tokens)) return false;
    const uint8_t *lits = in + 13 + token_len;
    uint32_t op = 0;
    uint32_t lp = 0;
    for (const LzToken &t : tokens) {
        if (t.lit > raw_len - op || t.lit > literal_len - lp) return false;
        std::memcpy(out + op, lits + lp, t.lit);
        op += t.lit;
        lp += t.lit;
        if (t.len > raw_len - op || t.dist == 0 || t.dist > op) return false;
        const uint32_t msrc = op - t.dist;
        for (uint32_t k = 0; k < t.len; ++k) out[op + k] = out[msrc + k];
        op += t.len;
    }
    if (lp > literal_len || literal_len - lp > raw_len - op) return false;
    const uint32_t tail = literal_len - lp;
    std::memcpy(out + op, lits + lp, tail);
    op += tail;
    lp = literal_len;
    return op == raw_len && lp == literal_len;
}


static bool read_uleb128_u32(const uint8_t *&p, const uint8_t *end, uint32_t &v) noexcept;

// Byte-aligned variant of the LZ sequence format used inside reversible ZIP
// recompression.  It trades a few percent of ratio for very fast decode and is
// only selected when exact compressed-size comparison makes it profitable.
static void lz_encode_tokens_bytealigned(const std::vector<LzToken> &tokens, std::vector<uint8_t> &out) {
    out.reserve(tokens.size() * 4 + 16);
    for (const LzToken &t : tokens) {
        write_uleb128_u32(out, t.lit);
        write_uleb128_u32(out, t.dist - 1);
        write_uleb128_u32(out, t.len - 4);
    }
}

static bool lz_decode_tokens_bytealigned(const uint8_t *data, size_t len, uint32_t nmatch,
                                         std::vector<LzToken> &tokens) {
    tokens.clear();
    tokens.reserve(nmatch);
    const uint8_t *p = data;
    const uint8_t *end = data + len;
    for (uint32_t i = 0; i < nmatch; ++i) {
        LzToken t{};
        uint32_t dm1 = 0, lm4 = 0;
        if (!read_uleb128_u32(p, end, t.lit) || !read_uleb128_u32(p, end, dm1) ||
            !read_uleb128_u32(p, end, lm4)) return false;
        t.dist = dm1 + 1;
        t.len = lm4 + 4;
        tokens.push_back(t);
    }
    return p == end;
}

static bool lz_reconstruct_tokens(const std::vector<LzToken> &tokens, const uint8_t *lits,
                                  uint32_t literal_len, uint8_t *out, uint32_t raw_len) {
    uint32_t op = 0, lp = 0;
    for (const LzToken &t : tokens) {
        if (t.lit > raw_len - op || t.lit > literal_len - lp) return false;
        std::memcpy(out + op, lits + lp, t.lit);
        op += t.lit;
        lp += t.lit;
        if (t.len > raw_len - op || t.dist == 0 || t.dist > op) return false;
        const uint32_t msrc = op - t.dist;
        for (uint32_t k = 0; k < t.len; ++k) out[op + k] = out[msrc + k];
        op += t.len;
    }
    if (lp > literal_len || literal_len - lp > raw_len - op) return false;
    const uint32_t tail = literal_len - lp;
    std::memcpy(out + op, lits + lp, tail);
    op += tail;
    return op == raw_len;
}

static std::vector<uint8_t> compress_lz_fast_block(const uint8_t *in, uint32_t len) {
    std::vector<LzToken> tokens = lz_parse_block(in, len, 16);
    std::vector<uint8_t> token_bytes;
    lz_encode_tokens_bytealigned(tokens, token_bytes);
    std::vector<uint8_t> literals;
    literals.reserve(len / 2 + 16);
    uint32_t pos = 0;
    for (const LzToken &t : tokens) {
        if (t.lit > len - pos || t.len > len - pos - t.lit || t.dist == 0 || t.dist > pos + t.lit)
            return std::vector<uint8_t>(in, in + len);
        literals.insert(literals.end(), in + pos, in + pos + t.lit);
        pos += t.lit + t.len;
    }
    literals.insert(literals.end(), in + pos, in + len);
    std::vector<uint8_t> out;
    out.reserve(13 + token_bytes.size() + literals.size());
    out.push_back(1);
    lz_append_u32(out, (uint32_t)tokens.size());
    lz_append_u32(out, (uint32_t)token_bytes.size());
    lz_append_u32(out, (uint32_t)literals.size());
    out.insert(out.end(), token_bytes.begin(), token_bytes.end());
    out.insert(out.end(), literals.begin(), literals.end());
    return out;
}

static bool decompress_lz_fast_block(const uint8_t *in, size_t in_len, uint8_t *out, uint32_t raw_len) {
    if (in_len < 13 || in[0] != 1) return false;
    const uint32_t nmatch = lz_read_u32(in + 1);
    const uint32_t token_len = lz_read_u32(in + 5);
    const uint32_t literal_len = lz_read_u32(in + 9);
    if ((uint64_t)token_len + literal_len + 13 != in_len) return false;
    std::vector<LzToken> tokens;
    if (!lz_decode_tokens_bytealigned(in + 13, token_len, nmatch, tokens)) return false;
    return lz_reconstruct_tokens(tokens, in + 13 + token_len, literal_len, out, raw_len);
}

static std::vector<uint8_t> compress_ppm_block(const uint8_t *in, uint32_t len, unsigned ppm_order = PPMD_ORDER) {
    std::vector<uint8_t> out;
    out.reserve(len / 6 + 64);

    CPpmd8 pp;
    Ppmd8_Construct(&pp);
    if (!Ppmd8_Alloc(&pp, ppmd_memory_for(len), &PPMD_STD_ALLOC)) return std::vector<uint8_t>(in, in + len);
    Ppmd8_Init(&pp, ppm_order, PPMD8_RESTORE_METHOD_RESTART);

    PpmdVecOut vo{{ppmd_vec_write}, &out};
    pp.Stream.Out = &vo.vt;
    Ppmd8_Init_RangeEnc(&pp);
    for (uint32_t i = 0; i < len; ++i) Ppmd8_EncodeSymbol(&pp, in[i]);
    Ppmd8_Flush_RangeEnc(&pp);

    Ppmd8_Free(&pp, &PPMD_STD_ALLOC);
    return out;
}


struct PpmdModelSnapshot {
    CPpmd8 hdr{};
    uint32_t min_off = 0, max_off = 0, found_off = 0;
    uint32_t lo_off = 0, hi_off = 0, text_off = 0, units_off = 0;
    uint32_t lo_len = 0, hi_len = 0, total_len = 0;
    std::vector<uint8_t> bytes;
};

static inline bool ppmd_snapshot_offset(const CPpmd8 &p, const void *ptr, uint32_t &off) {
    const Byte *q = (const Byte *)ptr;
    if (!p.Base || q < p.Base || q > p.Base + p.AlignOffset + p.Size) return false;
    off = (uint32_t)(q - p.Base);
    return true;
}

static bool ppmd_snapshot_create(const CPpmd8 &p, PpmdModelSnapshot &s) {
    if (!p.Base || !p.LoUnit || !p.HiUnit || !p.Text || !p.UnitsStart) return false;
    const uint32_t total = p.AlignOffset + p.Size;
    if (!ppmd_snapshot_offset(p, p.MinContext, s.min_off) ||
        !ppmd_snapshot_offset(p, p.MaxContext, s.max_off) ||
        !ppmd_snapshot_offset(p, p.FoundState, s.found_off) ||
        !ppmd_snapshot_offset(p, p.LoUnit, s.lo_off) ||
        !ppmd_snapshot_offset(p, p.HiUnit, s.hi_off) ||
        !ppmd_snapshot_offset(p, p.Text, s.text_off) ||
        !ppmd_snapshot_offset(p, p.UnitsStart, s.units_off)) return false;
    if (s.lo_off > s.hi_off || s.hi_off > total) return false;
    s.hdr = p;
    s.lo_len = s.lo_off;
    s.hi_len = total - s.hi_off;
    s.total_len = total;
    s.bytes.resize((size_t)s.lo_len + s.hi_len);
    if (s.lo_len) std::memcpy(s.bytes.data(), p.Base, s.lo_len);
    if (s.hi_len) std::memcpy(s.bytes.data() + s.lo_len, p.Base + s.hi_off, s.hi_len);
    return true;
}

static bool ppmd_snapshot_clone(const PpmdModelSnapshot &s, CPpmd8 &p) {
    Ppmd8_Construct(&p);
    if (!Ppmd8_Alloc(&p, s.hdr.Size, &PPMD_STD_ALLOC)) return false;
    Byte *base = p.Base;
    p = s.hdr;
    p.Base = base;
    if (s.hi_off > s.total_len || s.lo_len > s.hi_off ||
        (uint64_t)s.lo_len + s.hi_len != s.bytes.size() || s.total_len != p.AlignOffset + p.Size) {
        Ppmd8_Free(&p, &PPMD_STD_ALLOC);
        return false;
    }
    if (s.lo_len) std::memcpy(p.Base, s.bytes.data(), s.lo_len);
    if (s.hi_len) std::memcpy(p.Base + s.hi_off, s.bytes.data() + s.lo_len, s.hi_len);
    p.MinContext = (CPpmd8_Context *)(void *)(p.Base + s.min_off);
    p.MaxContext = (CPpmd8_Context *)(void *)(p.Base + s.max_off);
    p.FoundState = (CPpmd_State *)(void *)(p.Base + s.found_off);
    p.LoUnit = p.Base + s.lo_off;
    p.HiUnit = p.Base + s.hi_off;
    p.Text = p.Base + s.text_off;
    p.UnitsStart = p.Base + s.units_off;
    return true;
}

static std::vector<uint8_t> compress_ppm_block_model(const uint8_t *in, uint32_t len, unsigned ppm_order,
                                                     uint32_t memsize, const PpmdModelSnapshot *warm,
                                                     PpmdModelSnapshot *snapshot_out) {
    std::vector<uint8_t> out;
    out.reserve(len / 6 + 64);
    CPpmd8 pp;
    if (warm) {
        if (!ppmd_snapshot_clone(*warm, pp)) return {};
    } else {
        Ppmd8_Construct(&pp);
        if (!Ppmd8_Alloc(&pp, memsize, &PPMD_STD_ALLOC)) return {};
        Ppmd8_Init(&pp, ppm_order, PPMD8_RESTORE_METHOD_RESTART);
    }
    PpmdVecOut vo{{ppmd_vec_write}, &out};
    pp.Stream.Out = &vo.vt;
    Ppmd8_Init_RangeEnc(&pp);
    for (uint32_t i = 0; i < len; ++i) Ppmd8_EncodeSymbol(&pp, in[i]);
    Ppmd8_Flush_RangeEnc(&pp);
    if (snapshot_out && !ppmd_snapshot_create(pp, *snapshot_out)) {
        Ppmd8_Free(&pp, &PPMD_STD_ALLOC);
        return {};
    }
    Ppmd8_Free(&pp, &PPMD_STD_ALLOC);
    return out;
}

static bool decompress_ppm_block_model(const uint8_t *in, size_t in_len, uint8_t *out, uint32_t raw_len,
                                       unsigned ppm_order, uint32_t memsize, const PpmdModelSnapshot *warm,
                                       PpmdModelSnapshot *snapshot_out) {
    CPpmd8 pp;
    if (warm) {
        if (!ppmd_snapshot_clone(*warm, pp)) return false;
    } else {
        Ppmd8_Construct(&pp);
        if (!Ppmd8_Alloc(&pp, memsize, &PPMD_STD_ALLOC)) return false;
        Ppmd8_Init(&pp, ppm_order, PPMD8_RESTORE_METHOD_RESTART);
    }

    PpmdMemIn mi{{ppmd_mem_read}, (const Byte *)in, in_len, 0, 0, false};
    pp.Stream.In = &mi.vt;
    if (!Ppmd8_Init_RangeDec(&pp)) {
        Ppmd8_Free(&pp, &PPMD_STD_ALLOC);
        return false;
    }
    for (uint32_t i = 0; i < raw_len; ++i) {
        if (mi.eof_error) {
            Ppmd8_Free(&pp, &PPMD_STD_ALLOC);
            return false;
        }
        int sym = Ppmd8_DecodeSymbol(&pp);
        if (sym < 0) {
            Ppmd8_Free(&pp, &PPMD_STD_ALLOC);
            return false;
        }
        out[i] = (uint8_t)sym;
    }
    if (mi.eof_error || mi.pos != mi.len) {
        Ppmd8_Free(&pp, &PPMD_STD_ALLOC);
        return false;
    }
    if (snapshot_out && !ppmd_snapshot_create(pp, *snapshot_out)) {
        Ppmd8_Free(&pp, &PPMD_STD_ALLOC);
        return false;
    }
    Ppmd8_Free(&pp, &PPMD_STD_ALLOC);
    return true;
}

static bool decompress_ppm_block(const uint8_t *in, size_t in_len, uint8_t *out, uint32_t raw_len, unsigned ppm_order = PPMD_ORDER);


static bool read_uleb128_u32(const uint8_t *&p, const uint8_t *end, uint32_t &v) noexcept;

// ---------------------------------------------------------------------------
// Canonical-subword PPM lane.  The payload is self-contained:
//   flags(1) ppm_order(1) dict_raw_len(uvar) dict_comp_len(uvar)
//   xfm_len(uvar) dictionary-payload transformed-stream-PPM-payload
// flags bit 0 means the serialized dictionary is itself PPM-compressed;
// otherwise it is stored.  The transform is only used on a measured win.
// ---------------------------------------------------------------------------
[[maybe_unused]] static std::vector<uint8_t> compress_subword_ppm_block(const uint8_t *in, uint32_t len, unsigned ppm_order) {
    XfmConfig cfg;
    cfg.mode = XfmMode::SubwordFold;
    cfg.order1 = CodeOrder::Alpha;
    cfg.order2 = CodeOrder::Alpha;
    DynDict dict;
    std::vector<uint8_t> xfm;
    if (!build_and_encode_subword(in, len, cfg, dict, xfm)) return {};
    if (xfm.size() >= len) return {};

    std::vector<uint8_t> dict_raw = serialize_dict(dict);
    std::vector<uint8_t> dict_ppm = compress_ppm_block(dict_raw.data(), (uint32_t)dict_raw.size(), ppm_order);
    const bool dict_compressed = dict_ppm.size() + 1 < dict_raw.size();
    const std::vector<uint8_t> &dict_payload = dict_compressed ? dict_ppm : dict_raw;
    std::vector<uint8_t> xfm_ppm = compress_ppm_block(xfm.data(), (uint32_t)xfm.size(), ppm_order);

    std::vector<uint8_t> out;
    out.reserve(16 + dict_payload.size() + xfm_ppm.size());
    out.push_back(dict_compressed ? 1 : 0);
    out.push_back((uint8_t)ppm_order);
    write_uleb128_u32(out, (uint32_t)dict_raw.size());
    write_uleb128_u32(out, (uint32_t)dict_payload.size());
    write_uleb128_u32(out, (uint32_t)xfm.size());
    out.insert(out.end(), dict_payload.begin(), dict_payload.end());
    out.insert(out.end(), xfm_ppm.begin(), xfm_ppm.end());
    return out;
}

static bool decompress_subword_ppm_block(const uint8_t *in, size_t in_len, uint8_t *out, uint32_t raw_len) {
    if (in_len < 4) return false;
    const uint8_t flags = in[0];
    if (flags & ~1u) return false;
    const unsigned ppm_order = in[1];
    if (ppm_order < 2 || ppm_order > PPMD8_MAX_ORDER) return false;
    const uint8_t *p = in + 2;
    const uint8_t *end = in + in_len;
    uint32_t dict_raw_len, dict_comp_len, xfm_len;
    if (!read_uleb128_u32(p, end, dict_raw_len) || !read_uleb128_u32(p, end, dict_comp_len) ||
        !read_uleb128_u32(p, end, xfm_len)) return false;
    if (dict_comp_len > (size_t)(end - p)) return false;
    std::vector<uint8_t> dict_raw(dict_raw_len);
    if (flags & 1) {
        if (!decompress_ppm_block(p, dict_comp_len, dict_raw.data(), dict_raw_len, ppm_order)) return false;
    } else {
        if (dict_comp_len != dict_raw_len) return false;
        std::memcpy(dict_raw.data(), p, dict_raw_len);
    }
    p += dict_comp_len;
    DynDict dict;
    if (!deserialize_dict(dict_raw.data(), dict_raw.size(), dict)) return false;
    std::vector<uint8_t> xfm(xfm_len);
    const size_t xfm_comp_len = (size_t)(end - p);
    if (!decompress_ppm_block(p, xfm_comp_len, xfm.data(), xfm_len, ppm_order)) return false;
    std::vector<uint8_t> raw;
    if (!inverse_transform(xfm.data(), xfm.size(), dict, raw, raw_len)) return false;
    if (raw.size() != raw_len) return false;
    std::memcpy(out, raw.data(), raw_len);
    return true;
}



struct ColumnarDetect {
    unsigned stride = 0;
    unsigned base = 0;
    std::vector<uint8_t> modes;
};

static inline double columnar_entropy0(const uint8_t *d, size_t n) {
    uint32_t hist[256] = {};
    for (size_t i = 0; i < n; ++i) ++hist[d[i]];
    double bits = 0.0;
    for (unsigned i = 0; i < 256; ++i) {
        if (!hist[i]) continue;
        bits += (double)hist[i] * std::log2((double)n / (double)hist[i]);
    }
    return bits / (double)n;
}

static inline double columnar_entropy1(const uint8_t *d, size_t n) {
    uint32_t ctx[256][256]{};
    uint32_t tot[256]{};
    for (size_t i = 1; i < n; ++i) {
        ++ctx[d[i - 1]][d[i]];
        ++tot[d[i - 1]];
    }
    double bits = 0.0;
    for (unsigned a = 0; a < 256; ++a) {
        if (!tot[a]) continue;
        for (unsigned b = 0; b < 256; ++b) {
            const uint32_t c = ctx[a][b];
            if (c) bits += (double)c * std::log2((double)tot[a] / (double)c);
        }
    }
    return bits / (double)n;
}

static inline uint8_t columnar_filter_byte(uint8_t v, unsigned mode, uint8_t p0, uint8_t p1) noexcept {
    if (mode == 1) return (uint8_t)(v - p0);
    if (mode == 2) return (uint8_t)(v ^ p0);
    if (mode == 3) return (uint8_t)(v - 2u * p0 + p1);
    return v;
}

static inline uint8_t columnar_unfilter_byte(uint8_t x, unsigned mode, uint8_t p0, uint8_t p1) noexcept {
    if (mode == 1) return (uint8_t)(x + p0);
    if (mode == 2) return (uint8_t)(x ^ p0);
    if (mode == 3) return (uint8_t)(x + 2u * p0 - p1);
    return x;
}

static void columnar_transform(const uint8_t *in, size_t n, unsigned stride, unsigned base,
                               const std::vector<uint8_t> &modes, uint8_t *out) {
    const size_t avail = n > base ? n - base : 0;
    const size_t q = stride ? avail / stride : 0;
    uint8_t *dst = out;
    for (unsigned lane = 0; lane < stride; ++lane) {
        uint8_t p0 = 0, p1 = 0;
        const unsigned mode = lane < modes.size() ? modes[lane] : 0;
        for (size_t r = 0; r < q; ++r) {
            const uint8_t v = in[base + r * stride + lane];
            *dst++ = columnar_filter_byte(v, mode, p0, p1);
            p1 = p0;
            p0 = v;
        }
    }
    if (base) {
        std::memcpy(dst, in, base);
        dst += base;
    }
    const size_t tail = base + q * stride;
    if (tail < n) std::memcpy(dst, in + tail, n - tail);
}

static bool columnar_inverse(const uint8_t *in, size_t n, unsigned stride, unsigned base,
                             const std::vector<uint8_t> &modes, uint8_t *out) {
    if (!stride || base >= stride || base > n) return false;
    const size_t q = (n - base) / stride;
    const size_t matrix = q * stride;
    const size_t tail_len = n - base - matrix;
    if ((uint64_t)matrix + base + tail_len != n) return false;
    const uint8_t *src = in;
    for (unsigned lane = 0; lane < stride; ++lane) {
        uint8_t p0 = 0, p1 = 0;
        const unsigned mode = lane < modes.size() ? modes[lane] : 0;
        for (size_t r = 0; r < q; ++r) {
            const uint8_t v = columnar_unfilter_byte(*src++, mode, p0, p1);
            out[base + r * stride + lane] = v;
            p1 = p0;
            p0 = v;
        }
    }
    if (base) {
        std::memcpy(out, src, base);
        src += base;
    }
    if (tail_len) std::memcpy(out + base + matrix, src, tail_len);
    return true;
}

static unsigned columnar_choose_mode(const uint8_t *in, size_t n, unsigned stride, unsigned base, unsigned lane) {
    const size_t q = (n - base) / stride;
    if (q < 16) return 0;
    std::vector<uint8_t> x(q);
    double best = 1e100;
    unsigned best_mode = 0;
    for (unsigned mode = 0; mode < 4; ++mode) {
        uint8_t p0 = 0, p1 = 0;
        for (size_t r = 0; r < q; ++r) {
            const uint8_t v = in[base + r * stride + lane];
            x[r] = columnar_filter_byte(v, mode, p0, p1);
            p1 = p0;
            p0 = v;
        }
        double e = 0.55 * columnar_entropy0(x.data(), q) + 0.45 * columnar_entropy1(x.data(), q);
        if (mode == 3) e += 0.04;
        if (e < best) {
            best = e;
            best_mode = mode;
        }
    }
    return best_mode;
}

static ColumnarDetect detect_columnar_records(const uint8_t *in, size_t len) {
    ColumnarDetect result;
    const size_t n = std::min<size_t>(len, 65536);
    if (n < 8192) return result;
    struct Cand { unsigned st, hits; };
    Cand top[4] = {{0,0},{0,0},{0,0},{0,0}};
    for (unsigned st = 4; st <= 128; ++st) {
        if (st * 8 >= n) continue;
        unsigned hits = 0;
        for (size_t i = st; i < n; ++i) hits += (in[i] == in[i - st]);
        const unsigned scaled = (unsigned)((uint64_t)hits * 1000000u / (n - st));
        if (scaled < 150000) continue;
        for (unsigned k = 0; k < 4; ++k) {
            if (scaled > top[k].hits) {
                for (unsigned j = 3; j > k; --j) top[j] = top[j - 1];
                top[k] = {st, scaled};
                break;
            }
        }
    }
    if (!top[0].st) return result;
    const double base_entropy = columnar_entropy1(in, n);
    if (!(base_entropy > 0.0)) return result;
    double best_ratio = 1.0;
    ColumnarDetect best;
    std::vector<uint8_t> sample_xfm(n);
    for (const Cand &cand : top) {
        if (!cand.st) continue;
        ColumnarDetect d;
        d.stride = cand.st;
        d.base = 0;
        d.modes.resize(cand.st);
        for (unsigned lane = 0; lane < cand.st; ++lane)
            d.modes[lane] = columnar_choose_mode(in, n, cand.st, 0, lane);
        columnar_transform(in, n, cand.st, 0, d.modes, sample_xfm.data());
        const double ratio = columnar_entropy1(sample_xfm.data(), n) / base_entropy;
        if (ratio < best_ratio) {
            best_ratio = ratio;
            best = std::move(d);
        }
    }
    if (best.stride && best_ratio < 0.58) return best;
    return result;
}

static std::vector<uint8_t> compress_columnar_block(const uint8_t *in, uint32_t len, const ColumnarDetect &det) {
    if (!det.stride || det.stride > 128 || det.modes.size() != det.stride) return {};
    std::vector<uint8_t> xfm(len);
    columnar_transform(in, len, det.stride, det.base, det.modes, xfm.data());
    std::vector<uint8_t> lz = compress_lz_block(xfm.data(), len);
    if (lz.empty()) return {};
    std::vector<uint8_t> out;
    const size_t mode_bytes = (det.stride * 2 + 7) / 8;
    out.reserve(lz.size() + mode_bytes + 8);
    write_uleb128_u32(out, det.stride);
    write_uleb128_u32(out, det.base);
    out.push_back(0);
    for (size_t i = 0; i < mode_bytes; ++i) {
        uint8_t v = 0;
        for (unsigned bit = 0; bit < 4; ++bit) {
            const unsigned lane = (unsigned)(i * 4 + bit);
            if (lane < det.stride) v |= (uint8_t)((det.modes[lane] & 3u) << (bit * 2));
        }
        out.push_back(v);
    }
    out.insert(out.end(), lz.begin(), lz.end());
    return out;
}

static bool decompress_columnar_block(const uint8_t *in, size_t in_len, uint8_t *out, uint32_t raw_len) {
    const uint8_t *p = in;
    const uint8_t *end = in + in_len;
    uint32_t stride = 0, base = 0;
    if (!read_uleb128_u32(p, end, stride) || !read_uleb128_u32(p, end, base) ||
        stride < 4 || stride > 128 || base >= stride || p >= end) return false;
    const uint8_t flags = *p++;
    if (flags != 0) return false;
    const size_t mode_bytes = (stride * 2 + 7) / 8;
    if ((size_t)(end - p) < mode_bytes) return false;
    std::vector<uint8_t> modes(stride);
    for (size_t i = 0; i < mode_bytes; ++i) {
        const uint8_t v = *p++;
        for (unsigned bit = 0; bit < 4; ++bit) {
            const unsigned lane = (unsigned)(i * 4 + bit);
            if (lane < stride) modes[lane] = (uint8_t)((v >> (bit * 2)) & 3u);
        }
    }
    std::vector<uint8_t> xfm(raw_len);
    if (!decompress_lz_block(p, (size_t)(end - p), xfm.data(), raw_len)) return false;
    return columnar_inverse(xfm.data(), raw_len, stride, base, modes, out);
}


// ---------------------------------------------------------------------------
// Fast adaptive range-coder primitives used by the raster-residual lane.
// This is a byte-oriented LZMA-style range coder; the bitwise adaptive models
// remain exact and deterministic in both directions.
// ---------------------------------------------------------------------------
struct FastRangeEnc {
    static constexpr uint32_t TOP = 1u << 24;
    uint64_t low = 0;
    uint32_t range = 0xffffffffu;
    uint8_t cache = 0;
    uint64_t cache_size = 1;
    std::vector<uint8_t> out;
    inline void shift_low() {
        if ((uint32_t)low < 0xff000000u || (uint32_t)(low >> 32) != 0) {
            uint8_t temp = cache;
            const uint8_t carry = (uint8_t)(low >> 32);
            do {
                out.push_back((uint8_t)(temp + carry));
                temp = 0xff;
            } while (--cache_size != 0);
            cache = (uint8_t)(low >> 24);
        }
        ++cache_size;
        low = (uint64_t)((uint32_t)low << 8);
    }
    inline void encode(uint32_t cum, uint32_t freq, uint32_t total) {
        range /= total;
        low += (uint64_t)cum * range;
        range *= freq;
        while (range < TOP) {
            range <<= 8;
            shift_low();
        }
    }
    inline void encode_bit_p(uint32_t p0, unsigned bit) {
        if (bit) encode(p0, 4096 - p0, 4096);
        else encode(0, p0, 4096);
    }
    inline void finish() {
        for (int i = 0; i < 5; ++i) shift_low();
    }
};

struct FastRangeDec {
    static constexpr uint32_t TOP = 1u << 24;
    static constexpr size_t MAX_OVERREAD_BYTES = 0;
    const uint8_t *p;
    size_t len;
    size_t pos = 0;
    size_t overread_bytes = 0;
    bool eof_error = false;
    uint32_t range = 0xffffffffu;
    uint32_t code = 0;
    FastRangeDec(const uint8_t *p_, size_t len_) : p(p_), len(len_) {
        if (len) ++pos;
        for (int i = 0; i < 4; ++i) code = (code << 8) | read();
    }
    inline uint8_t read() {
        if (pos < len) return p[pos++];
        ++overread_bytes;
        if (overread_bytes > MAX_OVERREAD_BYTES) eof_error = true;
        return 0;
    }
    inline bool finished_exactly() const { return !eof_error && pos == len && len >= 5; }
    inline uint32_t freq(uint32_t total) const { return code / (range / total); }
    inline void remove(uint32_t cum, uint32_t f, uint32_t total) {
        range /= total;
        code -= cum * range;
        range *= f;
        while (range < TOP) {
            range <<= 8;
            code = (code << 8) | read();
        }
    }
    inline unsigned decode_bit_p(uint32_t p0) {
        const uint32_t f = freq(4096);
        const unsigned bit = f >= p0;
        if (bit) remove(p0, 4096 - p0, 4096);
        else remove(0, p0, 4096);
        return bit;
    }
};

static inline void fast_adapt_bit(uint16_t &p, unsigned bit, int shift) noexcept {
    const int target = (1 - (int)bit) << 12;
    p = (uint16_t)std::max(16, std::min(4080, (int)p + ((target - (int)p) >> shift)));
}

static inline void fast_encode_adaptive_bit(FastRangeEnc &e, uint16_t &p, unsigned bit, int shift) {
    e.encode_bit_p(p, bit);
    fast_adapt_bit(p, bit, shift);
}

static inline unsigned fast_decode_adaptive_bit(FastRangeDec &d, uint16_t &p, int shift) {
    const unsigned bit = d.decode_bit_p(p);
    fast_adapt_bit(p, bit, shift);
    return bit;
}

// ---------------------------------------------------------------------------
// Auto-detected little-endian u16 raster residual lane.  The wake test is the
// integer lag-2 even/odd phase-equality contrast required for 16-bit sample
// data.  Width and row phase are estimated only from integer horizontal and
// vertical sample differences.  The coder uses a CALIC-style GAP predictor,
// sign-folded residuals, and two mixed sparse binary context families for the
// low residual byte.  The high byte is almost implied by the low byte for
// small residuals, so it is coded as a tiny exception stream.
// ---------------------------------------------------------------------------
struct U16DetectResult {
    bool ok = false;
    int high_phase = 0;
    int width = 0;
    int phase = 0;
};

static inline int u16_absdiff_at(const std::vector<uint16_t> &s, size_t i, size_t back) noexcept {
    return std::abs((int)s[i] - (int)s[i - back]);
}

static U16DetectResult detect_u16_raster(const uint8_t *in, uint32_t len) noexcept {
    U16DetectResult r;
    if (len < 32768 || (len & 1)) return r;
    const uint32_t nscan = std::min<uint32_t>(len, 65536);
    uint32_t eq2[2] = {0, 0}, eq1[2] = {0, 0}, tot[2] = {0, 0};
    for (uint32_t i = 2; i < nscan; ++i) {
        const unsigned ph = i & 1;
        eq2[ph] += in[i] == in[i - 2];
        eq1[ph] += in[i] == in[i - 1];
        ++tot[ph];
    }
    int hp = -1;
    for (unsigned p0 = 0; p0 < 2; ++p0) {
        const unsigned lp = p0 ^ 1;
        if (!tot[p0] || !tot[lp]) continue;
        const uint64_t q2h = ((uint64_t)eq2[p0] << 12) / tot[p0];
        const uint64_t q2l = ((uint64_t)eq2[lp] << 12) / tot[lp];
        const uint64_t q1h = ((uint64_t)eq1[p0] << 12) / tot[p0];
        if (q2h >= 1434 && (int64_t)q2h - (int64_t)q2l >= 1024 &&
            (int64_t)q2h - (int64_t)q1h >= 819) {
            hp = (int)p0;
            break;
        }
    }
    if (hp < 0) return r;

    // Convert to sample order.  high_phase=1 is normal little-endian low/high
    // byte order starting at byte zero; high_phase=0 is the phase-shifted case.
    const size_t ns = len / 2;
    std::vector<uint16_t> s(ns);
    for (size_t i = 0; i < ns; ++i) {
        const size_t lo_i = 2 * i + (hp ? 0 : 1);
        const size_t hi_i = 2 * i + (hp ? 1 : 0);
        if (hi_i < len) s[i] = (uint16_t)(in[lo_i] | ((uint16_t)in[hi_i] << 8));
    }
    const size_t nuse = std::min<size_t>(ns, 50000);
    if (nuse < 12000) return r;

    constexpr int WMIN = 256, WMAX = 4096;
    constexpr int COARSE_MAX = (WMAX - WMIN) / 16;
    std::vector<uint64_t> acc(COARSE_MAX + 1, 0);
    std::vector<uint32_t> cnt(COARSE_MAX + 1, 0);
    const size_t start = 4096;
    for (int k = 0; k <= COARSE_MAX; ++k) {
        const int w = WMIN + 16 * k;
        if ((size_t)w >= nuse) break;
        uint64_t a = 0;
        for (size_t i = start; i < nuse; ++i) a += (uint32_t)std::min(u16_absdiff_at(s, i, (size_t)w), 255);
        acc[k] = a;
        cnt[k] = (uint32_t)(nuse - start);
    }
    int best = 0;
    for (int k = 1; k <= COARSE_MAX; ++k) if (cnt[k] && (!cnt[best] || acc[k] * cnt[best] < acc[best] * cnt[k])) best = k;
    if (!cnt[best]) return r;
    const int cw = WMIN + 16 * best;
    uint64_t bestscore = UINT64_MAX;
    int bestw = 0;
    const int rl = std::max(WMIN, cw - 16), rr = std::min((int)std::min<size_t>(WMAX, nuse - 2), cw + 16);
    const size_t rstart = std::min<size_t>(8192, nuse / 3);
    for (int w = rl; w <= rr; ++w) {
        uint64_t a = 0;
        for (size_t i = rstart; i < nuse; ++i) a += (uint32_t)std::min(u16_absdiff_at(s, i, (size_t)w), 255);
        if (a < bestscore) { bestscore = a; bestw = w; }
    }
    if (!bestw) return r;

    // Row phase is the modulo position with a large horizontal-difference peak.
    const int w = bestw;
    const size_t rows = std::min<size_t>(64, ns / w);
    if (rows < 8) return r;
    std::vector<uint64_t> sums(w, 0), cnts(w, 0);
    const size_t lim = rows * (size_t)w;
    for (size_t i = 1; i < lim; ++i) {
        sums[i % (size_t)w] += (uint64_t)std::abs((int)s[i] - (int)s[i - 1]);
        ++cnts[i % (size_t)w];
    }
    int mp = 0;
    for (int i = 1; i < w; ++i) if (sums[i] * cnts[mp] > sums[mp] * cnts[i]) mp = i;
    std::vector<uint64_t> means(w);
    for (int i = 0; i < w; ++i) means[i] = cnts[i] ? sums[i] / cnts[i] : 0;
    std::vector<uint64_t> ord = means;
    std::sort(ord.begin(), ord.end());
    const uint64_t med = ord[w / 2];
    if (!med || means[mp] < med * 4) return r;
    r.ok = true;
    r.high_phase = hp;
    r.width = w;
    r.phase = 0;
    return r;
}

static inline int u16_qgrad(int g) noexcept {
    const int a = std::abs(g);
    const int mag = a == 0 ? 0 : a <= 2 ? 1 : a <= 6 ? 2 : a <= 20 ? 3 : 4;
    return g < 0 ? -mag : mag;
}

static inline std::pair<int, bool> u16_fold365(int q1, int q2, int q3) noexcept {
    const int raw = (q1 + 4) + 9 * (q2 + 4) + 81 * (q3 + 4);
    return {std::min(raw, 728 - raw), raw > 364};
}

struct U16GapState {
    int pred = 0;
    int fold_ctx = 0;
    int act_ctx = 0;
    bool flip = false;
};

static inline U16GapState u16_gap_state(const std::vector<uint16_t> &s, size_t i, int width, int phase) noexcept {
    int col = (int)((i + (size_t)width - (size_t)phase) % (size_t)width);
    const int a = (i && col) ? s[i - 1] : 0;
    const int aa = (i >= 2 && col >= 2) ? s[i - 2] : 0;
    const int t = i >= (size_t)width ? s[i - width] : 0;
    const int nw = (i >= (size_t)width && col) ? s[i - width - 1] : 0;
    const int ne = (i >= (size_t)width && col < width - 1) ? s[i - width + 1] : 0;
    const int nn = i >= (size_t)2 * width ? s[i - 2 * width] : 0;
    const int nne = (i >= (size_t)2 * width && col < width - 1) ? s[i - 2 * width + 1] : 0;
    const int dh = std::abs(a - aa) + std::abs(t - nw) + std::abs(t - ne);
    const int dv = std::abs(a - nw) + std::abs(t - nn) + std::abs(ne - nne);
    const int d = dv - dh;
    const int base = ((a + t) >> 1) + ((ne - nw) >> 2);
    int p;
    if (d > 80) p = a;
    else if (d < -80) p = t;
    else if (d > 32) p = (base + a) >> 1;
    else if (d > 8) p = (3 * base + a) >> 2;
    else if (d < -32) p = (base + t) >> 1;
    else if (d < -8) p = (3 * base + t) >> 2;
    else p = base;
    const int q1 = u16_qgrad(ne - t), q2 = u16_qgrad(t - nw), q3 = u16_qgrad(nw - a);
    const auto f = u16_fold365(q1, q2, q3);
    const int qa = std::min(std::abs(q1) + std::abs(q2) + std::abs(q3), 12);
    int ah = a >> 8;
    if (ah < 32) ah = std::max(ah, 0);
    else ah = 32 + std::min((ah - 32) >> 3, 7);
    ah = std::min(ah, 39);
    return {p, f.first, qa * 40 + ah, f.second};
}

static inline int u16_bit_node(int bitpos, int prefix) noexcept {
    return (1 << bitpos) - 1 + prefix;
}

static inline void u16_encode_mixed_bit(FastRangeEnc &e, uint16_t &pa, uint16_t &pb, unsigned bit, int shift) {
    const uint32_t pm = ((uint32_t)pa + pb) >> 1;
    e.encode_bit_p(pm, bit);
    fast_adapt_bit(pa, bit, shift);
    fast_adapt_bit(pb, bit, shift);
}

static inline unsigned u16_decode_mixed_bit(FastRangeDec &d, uint16_t &pa, uint16_t &pb, int shift) {
    const uint32_t pm = ((uint32_t)pa + pb) >> 1;
    const unsigned bit = d.decode_bit_p(pm);
    fast_adapt_bit(pa, bit, shift);
    fast_adapt_bit(pb, bit, shift);
    return bit;
}

static std::vector<uint8_t> compress_u16raster_block(const uint8_t *in, uint32_t len, const U16DetectResult &det) {
    constexpr int SHIFT = 5;
    const size_t ns = len / 2;
    std::vector<uint16_t> s(ns);
    for (size_t i = 0; i < ns; ++i) {
        const size_t lo_i = 2 * i + (det.high_phase ? 0 : 1);
        const size_t hi_i = 2 * i + (det.high_phase ? 1 : 0);
        s[i] = (uint16_t)(in[lo_i] | ((uint16_t)in[hi_i] << 8));
    }

    std::vector<uint16_t> plow((size_t)520 * 255, 2048);
    std::vector<uint16_t> pexc((size_t)520 * 256, 3900);
    FastRangeEnc loenc, hienc;
    for (size_t i = 0; i < ns; ++i) {
        const U16GapState gs = u16_gap_state(s, i, det.width, det.phase);
        int r = (int)s[i] - gs.pred;
        if (gs.flip) r = -r;
        const uint16_t rr = (uint16_t)r;
        const unsigned lo = rr & 255;
        const unsigned hi = rr >> 8;
        const size_t base_a = (size_t)gs.act_ctx * 255;
        const size_t base_f = (size_t)gs.fold_ctx * 255;
        int prefix = 0;
        for (int bp = 0; bp < 8; ++bp) {
            const unsigned bit = (lo >> (7 - bp)) & 1u;
            const int node = u16_bit_node(bp, prefix);
            u16_encode_mixed_bit(loenc, plow[base_a + node], plow[base_f + node], bit, SHIFT);
            prefix = (prefix << 1) | (int)bit;
        }
        const int expected = lo < 128 ? 0 : 255;
        const unsigned exc = (int)hi != expected;
        fast_encode_adaptive_bit(hienc, pexc[(size_t)gs.act_ctx * 256 + lo], exc, SHIFT);
        if (exc) hienc.encode(hi, 1, 256);
    }
    loenc.finish();
    hienc.finish();

    std::vector<uint8_t> out;
    out.reserve(12 + loenc.out.size() + hienc.out.size());
    out.push_back(1); // format revision
    out.push_back((uint8_t)det.high_phase);
    write_uleb128_u32(out, (uint32_t)det.width);
    write_uleb128_u32(out, (uint32_t)det.phase);
    write_uleb128_u32(out, (uint32_t)loenc.out.size());
    out.insert(out.end(), loenc.out.begin(), loenc.out.end());
    out.insert(out.end(), hienc.out.begin(), hienc.out.end());
    return out;
}

static bool decompress_u16raster_block(const uint8_t *in, size_t in_len, uint8_t *out, uint32_t raw_len) {
    if (in_len < 5 || in[0] != 1 || in[1] > 1 || (raw_len & 1)) return false;
    constexpr int SHIFT = 5;
    const uint8_t *p = in + 2;
    const uint8_t *end = in + in_len;
    uint32_t width = 0, phase = 0, lo_len = 0;
    if (!read_uleb128_u32(p, end, width) || !read_uleb128_u32(p, end, phase) ||
        !read_uleb128_u32(p, end, lo_len)) return false;
    if (!width || width > 4096 || phase >= width || lo_len > (size_t)(end - p)) return false;
    const int high_phase = in[1];
    const size_t ns = raw_len / 2;
    FastRangeDec lod(p, lo_len), hid(p + lo_len, (size_t)(end - p) - lo_len);
    std::vector<uint16_t> s(ns);
    std::vector<uint16_t> plow((size_t)520 * 255, 2048);
    std::vector<uint16_t> pexc((size_t)520 * 256, 3900);
    for (size_t i = 0; i < ns; ++i) {
        const U16GapState gs = u16_gap_state(s, i, (int)width, (int)phase);
        const size_t base_a = (size_t)gs.act_ctx * 255;
        const size_t base_f = (size_t)gs.fold_ctx * 255;
        unsigned lo = 0;
        int prefix = 0;
        for (int bp = 0; bp < 8; ++bp) {
            const int node = u16_bit_node(bp, prefix);
            const unsigned bit = u16_decode_mixed_bit(lod, plow[base_a + node], plow[base_f + node], SHIFT);
            lo = (lo << 1) | bit;
            prefix = (prefix << 1) | (int)bit;
        }
        const int expected = lo < 128 ? 0 : 255;
        const unsigned exc = fast_decode_adaptive_bit(hid, pexc[(size_t)gs.act_ctx * 256 + lo], SHIFT);
        unsigned hi = (unsigned)expected;
        if (exc) {
            uint32_t sym = hid.freq(256);
            if (sym > 255) sym = 255;
            hid.remove(sym, 1, 256);
            hi = sym;
        }
        int r = (int)((hi << 8) | lo);
        if (gs.flip) r = -r;
        s[i] = (uint16_t)(gs.pred + r);
        const size_t lo_i = 2 * i + (high_phase ? 0 : 1);
        const size_t hi_i = 2 * i + (high_phase ? 1 : 0);
        out[lo_i] = (uint8_t)s[i];
        out[hi_i] = (uint8_t)(s[i] >> 8);
    }
    return !lod.eof_error && !hid.eof_error;
}


static inline std::vector<uint8_t> compress_raster2d_block(const uint8_t *in, uint32_t len, uint32_t width_hint) {
    const pipr_raster2d::Detection det = pipr_raster2d::detect_raster(in, len, width_hint);
    if (!det.valid) return {};
    std::vector<uint8_t> payload;
    if (!pipr_raster2d::compress_raster(in, len, det, payload)) return {};
    return payload;
}

static inline bool decompress_raster2d_block(const uint8_t *in, size_t in_len, uint8_t *out, uint32_t raw_len) {
    return pipr_raster2d::decompress_raster(in, in_len, out, raw_len);
}


// ---------------------------------------------------------------------------
// Generalized scientific fixed-record lane.  The transform itself lives in
// pipr_fusion::qrecord so the balanced and fast embedded engines share exactly
// one implementation.  The fast tier uses a compact byte-context bitwise range
// coder tuned for zigzag-varint planes rather than paying for a second deep CM
// model; the method remains self-describing and exactly reversible.
// ---------------------------------------------------------------------------

static inline unsigned qrecord_byte_class(unsigned b) noexcept {
    if (b < 2) return b;
    if (b < 8) return 2 + (b >> 2);
    if (b < 32) return 4 + (b >> 3);
    if (b < 128) return 8 + (b >> 4);
    return 16 + (b >> 5);
}

static inline int qrecord_bit_node(int bitpos, int prefix) noexcept {
    return (1 << bitpos) - 1 + prefix;
}

static inline void qrecord_mix_encode(FastRangeEnc &enc, uint16_t &full, uint16_t &cls,
                                      unsigned bit) {
    // Exact-previous-byte and quantized-previous-byte contexts use a fixed
    // 2:3 full:class mixture, with both adaptations at shift 4.  The mixture
    // is deterministic, so decode needs no side information.
    const uint32_t pm = ((uint32_t)full * 2 + (uint32_t)cls * 3) / 5;
    enc.encode_bit_p(pm, bit);
    fast_adapt_bit(full, bit, 4);
    fast_adapt_bit(cls, bit, 4);
}

static inline unsigned qrecord_mix_decode(FastRangeDec &dec, uint16_t &full, uint16_t &cls) {
    const uint32_t pm = ((uint32_t)full * 2 + (uint32_t)cls * 3) / 5;
    const unsigned bit = dec.decode_bit_p(pm);
    fast_adapt_bit(full, bit, 4);
    fast_adapt_bit(cls, bit, 4);
    return bit;
}

static std::vector<uint8_t> compress_qrecord_fastcm(const uint8_t *in, uint32_t len) {
    FastRangeEnc enc;
    std::vector<uint16_t> full_ctx(256 * 255, 2048);
    std::vector<uint16_t> class_ctx(64 * 255, 2048);
    unsigned prev = 0;
    for (uint32_t i = 0; i < len; ++i) {
        const uint8_t b = in[i];
        const unsigned pc = qrecord_byte_class(prev);
        int prefix = 0;
        for (int bp = 0; bp < 8; ++bp) {
            const unsigned bit = (b >> (7 - bp)) & 1u;
            const int node = qrecord_bit_node(bp, prefix);
            qrecord_mix_encode(enc, full_ctx[prev * 255 + node], class_ctx[pc * 255 + node], bit);
            prefix = (prefix << 1) | (int)bit;
        }
        prev = b;
    }
    enc.finish();
    return std::move(enc.out);
}

static bool decompress_qrecord_fastcm(const uint8_t *in, size_t in_len, uint8_t *out, uint32_t raw_len) {
    FastRangeDec dec(in, in_len);
    std::vector<uint16_t> full_ctx(256 * 255, 2048);
    std::vector<uint16_t> class_ctx(64 * 255, 2048);
    unsigned prev = 0;
    for (uint32_t i = 0; i < raw_len; ++i) {
        const unsigned pc = qrecord_byte_class(prev);
        int prefix = 0;
        unsigned b = 0;
        for (int bp = 0; bp < 8; ++bp) {
            const int node = qrecord_bit_node(bp, prefix);
            const unsigned bit = qrecord_mix_decode(dec, full_ctx[prev * 255 + node], class_ctx[pc * 255 + node]);
            b = (b << 1) | bit;
            prefix = (prefix << 1) | (int)bit;
        }
        out[i] = (uint8_t)b;
        prev = b;
    }
    return dec.finished_exactly();
}

static std::vector<uint8_t> compress_qrecord_block(const uint8_t *in, uint32_t len,
                                                   const pipr_fusion::qrecord::Detected &det,
                                                   double *h1_ratio_out = nullptr) {
    namespace qr = pipr_fusion::qrecord;
    std::vector<uint8_t> xfm;
    xfm.reserve(len);
    if (!qr::build_transform(in, len, det, xfm) || xfm.empty() || xfm.size() > UINT32_MAX) return {};
    if (!qr::transform_entropy_gate(in, len, xfm.data(), xfm.size())) return {};

    std::vector<uint8_t> cm = compress_qrecord_fastcm(xfm.data(), (uint32_t)xfm.size());
    if (cm.empty()) return {};

    // The flat adaptive coder is normally strongest on the sparse varint
    // planes.  Only when it looks weak do we pay for the fast LZ candidate;
    // this preserves exact compressed-size competition without slowing the
    // strong SAO/synthetic path down with a known-inferior second pass.
    std::vector<uint8_t> best = std::move(cm);
    uint8_t codec = 1;

    // PPMd order 16 is occasionally much stronger on highly repetitive
    // low-order qrecord planes (notably quantized big-endian tables), while it
    // is consistently worse on SAO's noisier residual mixture.  A cheap exact
    // order-1 entropy statistic separates those regimes; order 8/12/16 were
    // compared during development and 16 was the best PPMd representative.
    const double xfm_h1 = qr::order1_entropy_bytes(xfm.data(), xfm.size());
    if (h1_ratio_out) *h1_ratio_out = xfm_h1 / (double)xfm.size();
    if (xfm_h1 * 5.0 < (double)xfm.size()) {
        std::vector<uint8_t> ppm = compress_ppm_block(xfm.data(), (uint32_t)xfm.size(), 16);
        if (!ppm.empty() && ppm.size() < best.size()) {
            best = std::move(ppm);
            codec = 3;
        }
    }

    if (best.size() * 4 > xfm.size() * 3) {
        std::vector<uint8_t> lz = compress_lz_block_chain(xfm.data(), (uint32_t)xfm.size(), 16);
        if (!lz.empty() && lz.size() < best.size()) {
            best = std::move(lz);
            codec = 2;
        }
    }

    std::vector<uint8_t> out;
    out.reserve(best.size() + 16 + det.fields.size() * 24);
    out.push_back(codec);
    qr::serialize_header(out, det, (uint32_t)xfm.size());
    out.insert(out.end(), best.begin(), best.end());
    return out;
}

static bool decompress_qrecord_block(const uint8_t *in, size_t in_len, uint8_t *out, uint32_t raw_len) {
    namespace qr = pipr_fusion::qrecord;
    if (!in || in_len < 4) return false;
    const uint8_t codec = in[0];
    qr::PayloadInfo info;
    if (!qr::parse_header(in + 1, in_len - 1, info)) return false;
    const size_t payload_off = 1 + info.header_len;
    if (payload_off >= in_len || info.base >= raw_len ||
        info.stride < qr::MIN_STRIDE || info.stride > qr::MAX_STRIDE) return false;
    const uint64_t max_xfm = (uint64_t)raw_len * 6 + 4096;
    if (info.xfm_len == 0 || (uint64_t)info.xfm_len > max_xfm) return false;
    std::vector<uint8_t> xfm(info.xfm_len);
    const uint8_t *payload = in + payload_off;
    const size_t payload_len = in_len - payload_off;
    bool ok = false;
    if (codec == 1) ok = decompress_qrecord_fastcm(payload, payload_len, xfm.data(), info.xfm_len);
    else if (codec == 2) ok = decompress_lz_block(payload, payload_len, xfm.data(), info.xfm_len);
    else if (codec == 3) ok = decompress_ppm_block(payload, payload_len, xfm.data(), info.xfm_len, 16);
    else return false;
    if (!ok) return false;
    return qr::inverse_transform(xfm.data(), xfm.size(), raw_len, info.stride, info.base,
                                 info.fields, out);
}

// ---------------------------------------------------------------------------
// Variable-length binary-record lane.  The generalized framing/schema transform
// is shared with the balanced tier.  Its transposed planes have a different
// statistical shape from qrecord's sparse varints: exact-order-1 and quantized
// byte contexts each win in different regions.  A tiny deterministic adaptive
// linear mixer (updated identically after encode/decode) captures that without
// paying for a full neural CM.  Shift/rate constants are wire-format fixed.
// ---------------------------------------------------------------------------

static inline int varrec_clamp_mixer_weight(int w) noexcept {
    return std::max(0, std::min(4096, w));
}

static inline int varrec_mix_probability(uint32_t p1, uint32_t p2, int w) noexcept {
    const int diff = (int)p2 - (int)p1;
    const int pm = (int)p1 + ((w * diff) >> 12);
    return std::max(16, std::min(4080, pm));
}

static inline void varrec_update_mixer(int16_t &ww, uint32_t p1, uint32_t p2,
                                       unsigned bit, int pm) noexcept {
    const int diff = (int)p2 - (int)p1;
    const int err = ((int)(1 - bit) << 12) - pm;
    ww = (int16_t)varrec_clamp_mixer_weight((int)ww + ((err * diff) >> 13));
}

static std::vector<uint8_t> compress_varrec_fastcm(const uint8_t *in, uint32_t len) {
    FastRangeEnc enc;
    std::vector<uint16_t> full_ctx(256 * 255, 2048);
    std::vector<uint16_t> class_ctx(64 * 255, 2048);
    std::vector<int16_t> mixer_w(256 * 255, 2048);
    unsigned prev = 0;
    for (uint32_t i = 0; i < len; ++i) {
        const uint8_t b = in[i];
        const unsigned pc = qrecord_byte_class(prev);
        int prefix = 0;
        for (int bp = 0; bp < 8; ++bp) {
            const unsigned bit = (b >> (7 - bp)) & 1u;
            const int node = qrecord_bit_node(bp, prefix);
            const size_t fi = (size_t)prev * 255 + node;
            uint16_t &full = full_ctx[fi];
            uint16_t &cls = class_ctx[pc * 255 + node];
            const uint32_t p1 = full, p2 = cls;
            const int pm = varrec_mix_probability(p1, p2, mixer_w[fi]);
            enc.encode_bit_p((uint32_t)pm, bit);
            varrec_update_mixer(mixer_w[fi], p1, p2, bit, pm);
            fast_adapt_bit(full, bit, 5);
            fast_adapt_bit(cls, bit, 5);
            prefix = (prefix << 1) | (int)bit;
        }
        prev = b;
    }
    enc.finish();
    return std::move(enc.out);
}

static bool decompress_varrec_fastcm(const uint8_t *in, size_t in_len, uint8_t *out, uint32_t raw_len) {
    FastRangeDec dec(in, in_len);
    std::vector<uint16_t> full_ctx(256 * 255, 2048);
    std::vector<uint16_t> class_ctx(64 * 255, 2048);
    std::vector<int16_t> mixer_w(256 * 255, 2048);
    unsigned prev = 0;
    for (uint32_t i = 0; i < raw_len; ++i) {
        const unsigned pc = qrecord_byte_class(prev);
        int prefix = 0;
        unsigned b = 0;
        for (int bp = 0; bp < 8; ++bp) {
            const int node = qrecord_bit_node(bp, prefix);
            const size_t fi = (size_t)prev * 255 + node;
            uint16_t &full = full_ctx[fi];
            uint16_t &cls = class_ctx[pc * 255 + node];
            const uint32_t p1 = full, p2 = cls;
            const int pm = varrec_mix_probability(p1, p2, mixer_w[fi]);
            const unsigned bit = dec.decode_bit_p((uint32_t)pm);
            varrec_update_mixer(mixer_w[fi], p1, p2, bit, pm);
            fast_adapt_bit(full, bit, 5);
            fast_adapt_bit(cls, bit, 5);
            b = (b << 1) | bit;
            prefix = (prefix << 1) | (int)bit;
        }
        out[i] = (uint8_t)b;
        prev = b;
    }
    return dec.finished_exactly();
}

static std::vector<uint8_t> compress_varrec_block(const uint8_t *in, uint32_t len) {
    namespace vr = pipr_fusion::varrec;
    vr::Detected det = vr::detect(in, len);
    if (det.frames.empty()) return {};
    std::vector<uint8_t> xfm;
    if (!vr::build_transform(in, len, det, xfm) || xfm.empty() || xfm.size() > UINT32_MAX) return {};

    std::vector<uint8_t> cm = compress_varrec_fastcm(xfm.data(), (uint32_t)xfm.size());
    if (cm.empty()) return {};
    std::vector<uint8_t> best = std::move(cm);
    uint8_t codec = 1;

    // Plane transposition exposes long multi-byte grammar repetitions on some
    // tagged formats.  The cheap exact order-1 entropy statistic reliably
    // separates that regime from noisy numeric databases, so only the former
    // pays for the order-16 PPM candidate.
    const double h1 = pipr_fusion::qrecord::order1_entropy_bytes(xfm.data(), xfm.size());
    if (h1 * 20.0 < (double)xfm.size() * 9.0) {
        std::vector<uint8_t> ppmx = compress_ppm_block(xfm.data(), (uint32_t)xfm.size(), 16);
        if (!ppmx.empty() && ppmx.size() < best.size()) {
            best = std::move(ppmx);
            codec = 3;
        }
    }
    if (best.size() * 4 > xfm.size() * 3) {
        std::vector<uint8_t> lzx = compress_lz_block_chain(xfm.data(), (uint32_t)xfm.size(), 16);
        if (!lzx.empty() && lzx.size() < best.size()) {
            best = std::move(lzx);
            codec = 2;
        }
    }

    std::vector<uint8_t> out;
    out.reserve(best.size() + 16 + det.ops.size() * 24);
    out.push_back(codec);
    vr::serialize_header(out, det, (uint32_t)xfm.size());
    out.insert(out.end(), best.begin(), best.end());
    return out;
}

static bool decompress_varrec_block(const uint8_t *in, size_t in_len, uint8_t *out, uint32_t raw_len) {
    namespace vr = pipr_fusion::varrec;
    if (!in || in_len < 4) return false;
    const uint8_t codec = in[0];
    vr::PayloadInfo info;
    if (!vr::parse_header(in + 1, in_len - 1, info)) return false;
    const size_t payload_off = 1 + info.header_len;
    if (payload_off >= in_len || info.row_count > raw_len) return false;
    const uint64_t max_xfm = (uint64_t)raw_len * 4 + 4096;
    if (info.xfm_len == 0 || (uint64_t)info.xfm_len > max_xfm) return false;
    std::vector<uint8_t> xfm(info.xfm_len);
    const uint8_t *payload = in + payload_off;
    const size_t payload_len = in_len - payload_off;
    bool ok = false;
    if (codec == 1) ok = decompress_varrec_fastcm(payload, payload_len, xfm.data(), info.xfm_len);
    else if (codec == 2) ok = decompress_lz_block(payload, payload_len, xfm.data(), info.xfm_len);
    else if (codec == 3) ok = decompress_ppm_block(payload, payload_len, xfm.data(), info.xfm_len, 16);
    else return false;
    if (!ok) return false;
    return vr::inverse_transform(xfm.data(), xfm.size(), raw_len, info, out);
}

// ---------------------------------------------------------------------------
// Container-aware hybrid lane.  ZIP/JAR members are already-deflated byte
// slices punctuated by highly repetitive local/central headers.  That is the
// exact regime where raw-literal LZ wins; the lower-entropy bytes before and
// after the container are usually much better in the PPMd lane.  The wire
// format is fixed PPM | LZ | PPM and stores only the two ZIP boundaries and
// the first two compressed lengths as ULEB128, so overhead is typically 13 B.
// The method remains fully general: parsing only selects a representation;
// every segment is independently reversible and bounds-checked.
// ---------------------------------------------------------------------------
static inline uint16_t zip_le16(const uint8_t *p) noexcept {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}
static inline uint32_t zip_le32(const uint8_t *p) noexcept {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static inline uint64_t zip_le64(const uint8_t *p) noexcept {
    return (uint64_t)zip_le32(p) | ((uint64_t)zip_le32(p + 4) << 32);
}

static inline uint32_t png_be32(const uint8_t *p) noexcept {
    return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) | ((uint32_t)p[2] << 8) | (uint32_t)p[3];
}

static bool zip_extent_at(const uint8_t *in, uint32_t len, uint32_t start, uint32_t &end_out) noexcept {
    uint64_t pos = start;
    unsigned local_count = 0;
    for (;;) {
        if (pos + 30 > len || zip_le32(in + pos) != 0x04034b50u) break;
        const uint16_t flags = zip_le16(in + pos + 6);
        const uint32_t csz = zip_le32(in + pos + 18);
        const uint32_t nl = zip_le16(in + pos + 26);
        const uint32_t xl = zip_le16(in + pos + 28);
        // Data-descriptor streams do not carry the compressed size here.  They
        // are valid ZIP, but this strict structural detector simply declines
        // them; declining only costs a compression opportunity, never correctness.
        if (flags & 8) return false;
        const uint64_t data = pos + 30u + nl + xl;
        if (data > len || csz > len - data) return false;
        pos = data + csz;
        ++local_count;
    }
    if (local_count < 3) return false;

    unsigned central_count = 0;
    while (pos + 46 <= len && zip_le32(in + pos) == 0x02014b50u) {
        const uint32_t nl = zip_le16(in + pos + 28);
        const uint32_t xl = zip_le16(in + pos + 30);
        const uint32_t cl = zip_le16(in + pos + 32);
        pos += 46u + nl + xl + cl;
        ++central_count;
        if (central_count > local_count + 8) return false;
    }
    if (central_count == 0 || pos + 22 > len || zip_le32(in + pos) != 0x06054b50u) return false;
    const uint32_t comment_len = zip_le16(in + pos + 20);
    pos += 22u + comment_len;
    if (pos > len) return false;
    end_out = (uint32_t)pos;
    return end_out > start && central_count >= local_count / 2;
}

static bool find_zip_extent(const uint8_t *in, uint32_t len, uint32_t &start_out, uint32_t &end_out) noexcept {
    if (len < 64) return false;
    for (uint32_t i = 0; i + 4 <= len; ++i) {
        if (in[i] == 'P' && in[i + 1] == 'K' && in[i + 2] == 3 && in[i + 3] == 4) {
            uint32_t end = 0;
            if (zip_extent_at(in, len, i, end) && end - i >= 32768) {
                start_out = i;
                end_out = end;
                return true;
            }
        }
    }
    return false;
}

static bool read_uleb128_u32(const uint8_t *&p, const uint8_t *end, uint32_t &v) noexcept {
    v = 0;
    unsigned shift = 0;
    for (unsigned i = 0;; ++i) {
        if (p >= end || i == 5) return false;
        const uint8_t x = *p++;
        if (i == 4 && x > 0x0f) return false;
        v |= (uint32_t)(x & 0x7f) << shift;
        if (!(x & 0x80)) return true;
        shift += 7;
    }
}


static std::atomic<int> g_runtime_threads{1};

// ---------------------------------------------------------------------------
// Reversible ZIP/deflate recompression lane.  Local-entry headers, central
// directory, stored entries, and non-reproducible deflate entries are copied
// byte-for-byte.  Method-8 entries are transformed only when the self-contained
// NCTR parser can re-encode them bit-for-bit; every other payload remains an
// opaque exact byte string.  No zlib runtime or shared library is involved.
// ---------------------------------------------------------------------------
struct ZipLocalEntry {
    uint32_t pos = 0;
    uint32_t hlen = 0;
    uint32_t method = 0;
    uint32_t csize = 0;
    uint32_t usize = 0;
};

static bool zip_parse_local_entries(const uint8_t *in, uint32_t len,
                                    std::vector<ZipLocalEntry> &entries, uint32_t &data_end) {
    entries.clear();
    uint32_t pos = 0;
    while (pos + 30 <= len && zip_le32(in + pos) == 0x04034b50u) {
        const uint32_t method = zip_le16(in + pos + 8);
        const uint32_t flags = zip_le16(in + pos + 6);
        const uint32_t csize = zip_le32(in + pos + 18);
        const uint32_t usize = zip_le32(in + pos + 22);
        const uint32_t nl = zip_le16(in + pos + 26);
        const uint32_t xl = zip_le16(in + pos + 28);
        const uint32_t hlen = 30u + nl + xl;
        if ((flags & 8) || (method != 0 && method != 8) || hlen > len - pos ||
            csize > len - pos - hlen) return false;
        entries.push_back({pos, hlen, method, csize, usize});
        pos += hlen + csize;
    }
    data_end = pos;
    return entries.size() >= 16 && pos < len;
}

// ---------------------------------------------------------------------------
// Parse-preserving ZIP/DEFLATE recompression (NCTR).  The transform below is
// representation-changing but not inference-based: every dynamic Huffman RLE
// choice, exact length/distance symbol, exact extra-bit value, block type,
// stored-block padding pattern, and final-byte padding pattern is explicitly
// serialized.  Encode additionally re-encodes every entry in memory and
// memcmp()s it against the original member bytes; any mismatch is copied as an
// opaque entry instead of being transformed.
// ---------------------------------------------------------------------------
enum NctrStreamId : unsigned {
    NCTR_SKELETON = 0,
    NCTR_CTRL = 1,
    NCTR_LITRUN = 2,
    NCTR_LIT = 3,
    NCTR_LENSYM = 4,
    NCTR_LENX = 5,
    NCTR_DISTSYM = 6,
    NCTR_DISTX = 7,
    NCTR_CLSYM = 8,
    NCTR_CLX = 9,
    NCTR_STORED = 10,
    NCTR_STREAM_COUNT = 11
};

struct NctrStreamSet {
    std::array<std::vector<uint8_t>, NCTR_STREAM_COUNT> s;
};

struct NctrPackBits {
    std::vector<uint8_t> out;
    uint64_t bitpos = 0;
    inline void write(uint32_t v, unsigned n) {
        for (unsigned i = 0; i < n; ++i) {
            if ((bitpos >> 3) == out.size()) out.push_back(0);
            if ((v >> i) & 1u) out[(size_t)(bitpos >> 3)] |= (uint8_t)(1u << (bitpos & 7u));
            ++bitpos;
        }
    }
};

struct NctrUnpackBits {
    const uint8_t *data = nullptr;
    size_t size = 0;
    uint64_t bitpos = 0;
    NctrUnpackBits() = default;
    void reset(const std::vector<uint8_t> &v) {
        data = v.data();
        size = v.size();
        bitpos = 0;
    }
    inline bool read(unsigned n, uint32_t &v) {
        v = 0;
        if ((uint64_t)n > (uint64_t)size * 8u - std::min(bitpos, (uint64_t)size * 8u)) return false;
        for (unsigned i = 0; i < n; ++i) {
            const uint32_t b = (data[bitpos >> 3] >> (bitpos & 7u)) & 1u;
            v |= b << i;
            ++bitpos;
        }
        return true;
    }
    inline bool finished() const {
        return bitpos <= (uint64_t)size * 8u && (uint64_t)size * 8u - bitpos < 8u;
    }
};

static inline void nctr_uvar(std::vector<uint8_t> &out, uint32_t v) {
    write_uleb128_u32(out, v);
}

// Canonical RFC-1951 length/distance code selection.  Version-4 NCTR streams
// store the exact match values (which are the actual semantic information) and
// re-derive the unique Huffman symbol/extra-bit split on reconstruction.  A
// stream that uses the technically representable duplicate 258 encoding is not
// normalized; the container scanner simply keeps that member opaque.
static inline bool nctr_length_canonical(uint32_t len, uint16_t &sym, uint8_t &extra) noexcept {
    if (len == 258) {
        sym = 285;
        extra = 0;
        return true;
    }
    if (len < 3 || len > 257) return false;
    for (uint32_t i = 0; i < 28; ++i) {
        const uint32_t base = nctrdef::detail::LENGTH_BASE[i];
        const unsigned eb = nctrdef::detail::LENGTH_EXTRA_BITS[i];
        const uint32_t past = base + ((1u << eb) - 1u);
        if (len >= base && len <= past) {
            sym = (uint16_t)(257u + i);
            extra = (uint8_t)(len - base);
            return true;
        }
    }
    return false;
}

static inline bool nctr_dist_canonical(uint32_t dist, uint8_t &sym, uint16_t &extra) noexcept {
    if (!dist || dist > 32768) return false;
    for (uint32_t i = 0; i < 30; ++i) {
        const uint32_t base = nctrdef::detail::DIST_BASE[i];
        const unsigned eb = nctrdef::detail::DIST_EXTRA_BITS[i];
        const uint32_t past = base + ((1u << eb) - 1u);
        if (dist >= base && dist <= past) {
            sym = (uint8_t)i;
            extra = (uint16_t)(dist - base);
            return true;
        }
    }
    return false;
}

// Predictive canonical-DEFLATE support shared by the ZIP and whole-container
// NCTR lanes.  When the exact deterministic zlib-equivalent encoder reproduces
// a member byte-for-byte, the container stores the member's uncompressed bytes
// plus a small preset id instead of serializing every LZ/Huffman decision.
static constexpr uint64_t NCTR_PREDICTIVE_MAX_OUTPUT = 8ull * 1024ull * 1024ull;

static bool nctr_reconstruct_output_bytes(const nctrdef::ParsedDeflate &p,
                                          std::vector<uint8_t> &out,
                                          uint64_t max_output = NCTR_PREDICTIVE_MAX_OUTPUT) {
    if (p.uncompressed_size > max_output ||
        p.uncompressed_size > (uint64_t)std::numeric_limits<size_t>::max()) return false;
    out.clear();
    out.reserve((size_t)p.uncompressed_size);
    std::array<uint8_t, 32768> window{};
    uint64_t outpos = 0;
    auto append = [&](uint8_t b) -> bool {
        if (outpos >= p.uncompressed_size) return false;
        window[outpos & 32767u] = b;
        out.push_back(b);
        ++outpos;
        return true;
    };
    for (const nctrdef::NctrDeflateBlock &blk : p.blocks) {
        if (blk.type == 0) {
            if (blk.stored_payload.size() != blk.stored_len) return false;
            for (uint8_t b : blk.stored_payload) {
                if (!append(b)) return false;
            }
            continue;
        }
        if (blk.type > 2) return false;
        for (const nctrdef::NctrDeflateToken &t : blk.tokens) {
            if (t.kind == 0) {
                if (!append(t.literal)) return false;
            } else {
                if (t.kind != 1 || t.length < 3 || t.length > 258 ||
                    !t.distance || t.distance > 32768 || t.distance > outpos) return false;
                for (uint32_t i = 0; i < t.length; ++i) {
                    const uint8_t b = window[(outpos - t.distance) & 32767u];
                    if (!append(b)) return false;
                }
            }
        }
    }
    return outpos == p.uncompressed_size && out.size() == (size_t)p.uncompressed_size;
}

static bool nctr_predictive_encode_bytes(const uint8_t *data, size_t size, uint8_t preset,
                                         std::vector<uint8_t> &encoded) {
    int level = 6, mem_level = 8;
    uint32_t token_limit = 0;
    if (!nctr::predictive_preset_params(preset, level, mem_level, token_limit)) return false;
    try {
        encoded = nctr::zdeflate::deflate_exact(data, size, level, mem_level, token_limit);
    } catch (...) {
        encoded.clear();
        return false;
    }
    return true;
}

static bool nctr_try_predictive_member(const uint8_t *payload, size_t csize,
                                       const nctrdef::ParsedDeflate &pd,
                                       std::vector<uint8_t> &output, uint8_t &preset) {
    preset = 0;
    output.clear();
    if ((!payload && csize) || !csize || pd.uncompressed_size > NCTR_PREDICTIVE_MAX_OUTPUT) return false;
    if (!nctr_reconstruct_output_bytes(pd, output)) return false;
    const unsigned preset_count = output.size() <= 1024u * 1024u ? 8u : 1u;
    std::vector<uint8_t> enc;
    for (unsigned pi = 0; pi < preset_count; ++pi) {
        const uint8_t *output_bytes = output.empty() ? nullptr : output.data();
        if (!nctr_predictive_encode_bytes(output_bytes, output.size(), (uint8_t)pi, enc)) continue;
        if (enc.size() == csize && std::memcmp(enc.data(), payload, csize) == 0) {
            preset = (uint8_t)pi;
            return true;
        }
    }
    output.clear();
    return false;
}

// Serialize a central directory without duplicating fields that are already
// byte-identical in the local headers.  This is a strict validation transform:
// any mismatch or structural surprise makes the caller retain the original
// central-directory bytes verbatim instead.
static bool zip_build_central_semantic(const uint8_t *in, uint32_t len,
                                       const std::vector<ZipLocalEntry> &entries,
                                       uint32_t data_end,
                                       std::vector<uint8_t> &central_out) {
    central_out.clear();
    uint32_t pos = data_end;
    central_out.reserve(entries.size() * 24 + 64);
    for (size_t i = 0; i < entries.size(); ++i) {
        if (pos + 46 > len || zip_le32(in + pos) != 0x02014b50u) return false;
        const ZipLocalEntry &e = entries[i];
        const uint8_t *lh = in + e.pos;
        const uint32_t local_nl = zip_le16(lh + 26);
        const uint32_t nl = zip_le16(in + pos + 28);
        const uint32_t xl = zip_le16(in + pos + 30);
        const uint32_t cl = zip_le16(in + pos + 32);
        if (nl != local_nl || pos + 46u + nl + xl + cl > len) return false;
        // Central fields that duplicate local-header fields must match exactly.
        if (zip_le16(in + pos + 6) != zip_le16(lh + 4) ||   // version needed
            zip_le16(in + pos + 8) != zip_le16(lh + 6) ||   // flags
            zip_le16(in + pos + 10) != zip_le16(lh + 8) ||  // method
            zip_le16(in + pos + 12) != zip_le16(lh + 10) || // time
            zip_le16(in + pos + 14) != zip_le16(lh + 12) || // date
            zip_le32(in + pos + 16) != zip_le32(lh + 14) || // crc
            zip_le32(in + pos + 20) != zip_le32(lh + 18) || // compressed size
            zip_le32(in + pos + 24) != zip_le32(lh + 22) || // uncompressed size
            zip_le32(in + pos + 42) != e.pos) return false; // local-header offset
        if (std::memcmp(in + pos + 46, lh + 30, nl) != 0) return false;

        // Central-specific fixed fields, in original little-endian byte order:
        // version-made-by, disk number, internal attrs, external attrs.
        central_out.push_back(in[pos + 4]);
        central_out.push_back(in[pos + 5]);
        central_out.push_back(in[pos + 34]);
        central_out.push_back(in[pos + 35]);
        central_out.push_back(in[pos + 36]);
        central_out.push_back(in[pos + 37]);
        for (unsigned k = 38; k < 42; ++k) central_out.push_back(in[pos + k]);
        nctr_uvar(central_out, xl);
        nctr_uvar(central_out, cl);
        const uint8_t *xc = in + pos + 46 + nl;
        central_out.insert(central_out.end(), xc, xc + xl + cl);
        pos += 46u + nl + xl + cl;
    }
    // Exactly one central record per local entry.  A further central signature
    // means the archive layout is not the strict layout represented here.
    if (pos + 4 <= len && zip_le32(in + pos) == 0x02014b50u) return false;
    central_out.insert(central_out.end(), in + pos, in + len);
    return true;
}

static bool zip_build_nctr_streams(const uint8_t *in, uint32_t len, NctrStreamSet &ns,
                                   uint64_t *stats_exact_entries = nullptr,
                                   uint64_t *stats_exact_compressed = nullptr) {
    std::vector<ZipLocalEntry> entries;
    uint32_t data_end = 0;
    if (!zip_parse_local_entries(in, len, entries, data_end)) return false;
    if (entries.size() > 100000) return false;

    uint64_t exact_entries = 0, exact_compressed = 0;
    std::vector<uint8_t> &skel = ns.s[NCTR_SKELETON];
    std::vector<uint8_t> &ctrl = ns.s[NCTR_CTRL];
    std::vector<uint8_t> &litrun = ns.s[NCTR_LITRUN];
    std::vector<uint8_t> &lits = ns.s[NCTR_LIT];
    std::vector<uint8_t> &lensym = ns.s[NCTR_LENSYM];
    std::vector<uint8_t> &distsym = ns.s[NCTR_DISTSYM];
    std::vector<uint8_t> &clsym = ns.s[NCTR_CLSYM];
    std::vector<uint8_t> &disthi = ns.s[NCTR_DISTX];
    std::vector<uint8_t> &stored = ns.s[NCTR_STORED];
    NctrPackBits lenx, clx;

    std::vector<uint8_t> central_semantic;
    const bool central_mode = zip_build_central_semantic(in, len, entries, data_end, central_semantic);
    skel.reserve(len / 5 + 4096);
    ctrl.reserve(entries.size() * 24);
    nctr_uvar(ctrl, (uint32_t)entries.size());
    ctrl.push_back(central_mode ? 1 : 0);

    std::vector<uint8_t> trial;
    std::vector<uint8_t> predictive_output;
    for (size_t ei = 0; ei < entries.size(); ++ei) {
        const ZipLocalEntry &e = entries[ei];
        skel.insert(skel.end(), in + e.pos, in + e.pos + e.hlen);
        const uint8_t *payload = in + e.pos + e.hlen;
        nctrdef::ParsedDeflate p;
        bool exact = false;
        if (e.method == 8 && e.csize && e.usize <= 64u * 1024 * 1024 &&
            nctrdef::parse_deflate(payload, e.csize, p) &&
            p.uncompressed_size == e.usize &&
            nctrdef::reencode_deflate(p, trial) &&
            trial.size() == e.csize &&
            std::memcmp(trial.data(), payload, e.csize) == 0) {
            exact = true;
        }

        uint8_t predictive_preset = 0;
        const bool predictive = exact &&
            nctr_try_predictive_member(payload, e.csize, p, predictive_output, predictive_preset);
        ctrl.push_back(!exact ? 0 : (predictive ? 2 : 1));
        if (!exact) {
            skel.insert(skel.end(), payload, payload + e.csize);
            continue;
        }
        ++exact_entries;
        exact_compressed += e.csize;

        if (predictive) {
            ctrl.push_back(predictive_preset);
            stored.insert(stored.end(), predictive_output.begin(), predictive_output.end());
            continue;
        }

        nctr_uvar(ctrl, (uint32_t)p.blocks.size());
        ctrl.push_back(p.trailing_pad_count);
        ctrl.push_back(p.trailing_pad_bits);
        for (const nctrdef::NctrDeflateBlock &blk : p.blocks) {
            ctrl.push_back(blk.type);
            if (blk.type == 0) {
                nctr_uvar(ctrl, blk.stored_len);
                ctrl.push_back(blk.stored_pad_count);
                ctrl.push_back(blk.stored_pad_bits);
                stored.insert(stored.end(), blk.stored_payload.begin(), blk.stored_payload.end());
                continue;
            }

            uint32_t nmatch = 0;
            for (const nctrdef::NctrDeflateToken &t : blk.tokens) nmatch += t.kind == 1;
            nctr_uvar(ctrl, nmatch);

            if (blk.type == 2) {
                ctrl.push_back((uint8_t)(blk.hlit - 257));
                ctrl.push_back((uint8_t)(blk.hdist - 1));
                ctrl.push_back((uint8_t)(blk.hclen - 4));
                for (unsigned ii = 0; ii < blk.hclen; ++ii)
                    ctrl.push_back(blk.cl_code_lengths[nctrdef::detail::CL_ORDER[ii]]);
                nctr_uvar(ctrl, (uint32_t)blk.cl_tokens.size());
                for (const nctrdef::NctrCodeLengthToken &ct : blk.cl_tokens) {
                    clsym.push_back(ct.sym);
                    clx.write(ct.extra, nctrdef::detail::cl_extra_bits(ct.sym));
                }
            }

            uint32_t run = 0;
            for (const nctrdef::NctrDeflateToken &t : blk.tokens) {
                if (t.kind == 0) {
                    ++run;
                    lits.push_back(t.literal);
                } else {
                    nctr_uvar(litrun, run);
                    run = 0;
                    if (t.len_sym < 257 || t.len_sym > 285 || t.dist_sym >= 30 ||
                        t.length < 3 || !t.distance) return false;
                    uint16_t canon_len_sym = 0, canon_dist_extra = 0;
                    uint8_t canon_len_extra = 0, canon_dist_sym = 0;
                    if (!nctr_length_canonical(t.length, canon_len_sym, canon_len_extra) ||
                        !nctr_dist_canonical(t.distance, canon_dist_sym, canon_dist_extra) ||
                        canon_len_sym != t.len_sym || canon_len_extra != t.len_extra ||
                        canon_dist_sym != t.dist_sym || canon_dist_extra != t.dist_extra) return false;
                    lensym.push_back((uint8_t)(t.len_sym - 257));
                    lenx.write(t.len_extra, nctrdef::detail::LENGTH_EXTRA_BITS[t.len_sym - 257]);
                    distsym.push_back((uint8_t)(t.distance & 0xffu));
                    disthi.push_back((uint8_t)(t.distance >> 8));
                }
            }
            nctr_uvar(litrun, run);
        }
    }
    if (central_mode) skel.insert(skel.end(), central_semantic.begin(), central_semantic.end());
    else skel.insert(skel.end(), in + data_end, in + len);
    ns.s[NCTR_LENX] = std::move(lenx.out);
    ns.s[NCTR_CLX] = std::move(clx.out);

    if (stats_exact_entries) *stats_exact_entries = exact_entries;
    if (stats_exact_compressed) *stats_exact_compressed = exact_compressed;
    return exact_compressed >= 32768;
}

// Order-0/order-1 mixed adaptive bitwise byte coder.  This is deliberately
// small and deterministic: each bit tree probability adapts with shift 4 and
// the two context orders are averaged.
static void nctr_abit_encode(const uint8_t *in, size_t len, std::vector<uint8_t> &out) {
    constexpr int SHIFT = 4;
    std::vector<uint16_t> p0(256, 2048);
    std::vector<uint16_t> p1((size_t)256 * 256, 2048);
    FastRangeEnc enc;
    enc.out.reserve(len / 2 + 16);
    uint8_t prev = 0;
    for (size_t i = 0; i < len; ++i) {
        const uint8_t x = in[i];
        const size_t base1 = (size_t)prev * 256;
        unsigned node = 1;
        for (int bp = 7; bp >= 0; --bp) {
            const unsigned bit = (x >> bp) & 1u;
            uint16_t &pa = p0[node];
            uint16_t &pb = p1[base1 + node];
            enc.encode_bit_p(((uint32_t)pa + pb) >> 1, bit);
            fast_adapt_bit(pa, bit, SHIFT);
            fast_adapt_bit(pb, bit, SHIFT);
            node = (node << 1) | bit;
        }
        prev = x;
    }
    enc.finish();
    out = std::move(enc.out);
}

static bool nctr_abit_decode(const uint8_t *in, size_t in_len, uint8_t *out, size_t raw_len) {
    constexpr int SHIFT = 4;
    FastRangeDec dec(in, in_len);
    std::vector<uint16_t> p0(256, 2048);
    std::vector<uint16_t> p1((size_t)256 * 256, 2048);
    uint8_t prev = 0;
    for (size_t i = 0; i < raw_len; ++i) {
        const size_t base1 = (size_t)prev * 256;
        unsigned node = 1;
        unsigned x = 0;
        for (int bp = 7; bp >= 0; --bp) {
            uint16_t &pa = p0[node];
            uint16_t &pb = p1[base1 + node];
            const unsigned bit = dec.decode_bit_p(((uint32_t)pa + pb) >> 1);
            fast_adapt_bit(pa, bit, SHIFT);
            fast_adapt_bit(pb, bit, SHIFT);
            x |= bit << bp;
            node = (node << 1) | bit;
        }
        out[i] = (uint8_t)x;
        prev = (uint8_t)x;
    }
    return !dec.eof_error;
}

// Five-bit categorical symbol coder shared by the DEFLATE length- and
// distance-symbol channels.  The fixed-width byte coder above wastes most of
// three high-bit positions; this version uses a 32-node binary tree and mixes
// global, order-1, and order-2 binary contexts.  Values 29..31 are impossible
// in valid streams but remain representable for format robustness.
[[maybe_unused]] static void nctr_sym5_encode(const uint8_t *in, size_t len, std::vector<uint8_t> &out) {
    constexpr int SHIFT = 3;
    std::vector<uint16_t> pg(64, 2048);
    std::vector<uint16_t> p1((size_t)30 * 64, 2048);
    std::vector<uint16_t> p2((size_t)30 * 30 * 64, 2048);
    FastRangeEnc enc;
    enc.out.reserve(len / 2 + 16);
    unsigned prev = 0, prev2 = 0;
    for (size_t i = 0; i < len; ++i) {
        const unsigned x = in[i];
        unsigned node = 1;
        const size_t b1 = (size_t)prev * 64;
        const size_t b2 = (size_t)(prev * 30 + prev2) * 64;
        for (int bp = 4; bp >= 0; --bp) {
            const unsigned bit = (x >> bp) & 1u;
            uint16_t &pa = pg[node];
            uint16_t &pb = p1[b1 + node];
            uint16_t &pc = p2[b2 + node];
            enc.encode_bit_p(((uint32_t)pa + pb + pc) / 3, bit);
            fast_adapt_bit(pa, bit, SHIFT);
            fast_adapt_bit(pb, bit, SHIFT);
            fast_adapt_bit(pc, bit, SHIFT);
            node = (node << 1) | bit;
        }
        prev2 = prev;
        prev = x;
    }
    enc.finish();
    out = std::move(enc.out);
}

static bool nctr_sym5_decode(const uint8_t *in, size_t in_len, uint8_t *out, size_t raw_len) {
    constexpr int SHIFT = 3;
    FastRangeDec dec(in, in_len);
    std::vector<uint16_t> pg(64, 2048);
    std::vector<uint16_t> p1((size_t)30 * 64, 2048);
    std::vector<uint16_t> p2((size_t)30 * 30 * 64, 2048);
    unsigned prev = 0, prev2 = 0;
    for (size_t i = 0; i < raw_len; ++i) {
        unsigned node = 1;
        unsigned x = 0;
        const size_t b1 = (size_t)prev * 64;
        const size_t b2 = (size_t)(prev * 30 + prev2) * 64;
        for (int bp = 4; bp >= 0; --bp) {
            uint16_t &pa = pg[node];
            uint16_t &pb = p1[b1 + node];
            uint16_t &pc = p2[b2 + node];
            const unsigned bit = dec.decode_bit_p(((uint32_t)pa + pb + pc) / 3);
            fast_adapt_bit(pa, bit, SHIFT);
            fast_adapt_bit(pb, bit, SHIFT);
            fast_adapt_bit(pc, bit, SHIFT);
            x |= bit << bp;
            node = (node << 1) | bit;
        }
        out[i] = (uint8_t)x;
        prev2 = prev;
        prev = x;
    }
    return !dec.eof_error;
}

// Three-way order-0/order-1/order-2 bitwise byte coder used for the ULEB
// literal-run channel.  The exact order-2 lane is sparse but small enough here
// (32 MiB of uint16 bit probabilities) and materially improves the highly
// repetitive zero/run-length byte patterns over order-1 mixing.
[[maybe_unused]] static void nctr_abit3_encode(const uint8_t *in, size_t len, std::vector<uint8_t> &out) {
    constexpr int SHIFT = 4;
    std::vector<uint16_t> p0(256, 2048);
    std::vector<uint16_t> p1((size_t)256 * 256, 2048);
    std::vector<uint16_t> p2((size_t)256 * 256 * 256, 2048);
    FastRangeEnc enc;
    enc.out.reserve(len / 3 + 16);
    uint8_t a = 0, b = 0;
    for (size_t i = 0; i < len; ++i) {
        const uint8_t x = in[i];
        const size_t b1 = (size_t)a * 256;
        const size_t b2 = ((size_t)a * 256 + b) * 256;
        unsigned node = 1;
        for (int bp = 7; bp >= 0; --bp) {
            const unsigned bit = (x >> bp) & 1u;
            uint16_t &pa = p0[node];
            uint16_t &pb = p1[b1 + node];
            uint16_t &pc = p2[b2 + node];
            enc.encode_bit_p(((uint32_t)pa + pb + pc) / 3, bit);
            fast_adapt_bit(pa, bit, SHIFT);
            fast_adapt_bit(pb, bit, SHIFT);
            fast_adapt_bit(pc, bit, SHIFT);
            node = (node << 1) | bit;
        }
        b = a;
        a = x;
    }
    enc.finish();
    out = std::move(enc.out);
}

static bool nctr_abit3_decode(const uint8_t *in, size_t in_len, uint8_t *out, size_t raw_len) {
    constexpr int SHIFT = 4;
    FastRangeDec dec(in, in_len);
    std::vector<uint16_t> p0(256, 2048);
    std::vector<uint16_t> p1((size_t)256 * 256, 2048);
    std::vector<uint16_t> p2((size_t)256 * 256 * 256, 2048);
    uint8_t a = 0, b = 0;
    for (size_t i = 0; i < raw_len; ++i) {
        const size_t b1 = (size_t)a * 256;
        const size_t b2 = ((size_t)a * 256 + b) * 256;
        unsigned node = 1;
        unsigned x = 0;
        for (int bp = 7; bp >= 0; --bp) {
            uint16_t &pa = p0[node];
            uint16_t &pb = p1[b1 + node];
            uint16_t &pc = p2[b2 + node];
            const unsigned bit = dec.decode_bit_p(((uint32_t)pa + pb + pc) / 3);
            fast_adapt_bit(pa, bit, SHIFT);
            fast_adapt_bit(pb, bit, SHIFT);
            fast_adapt_bit(pc, bit, SHIFT);
            x |= bit << bp;
            node = (node << 1) | bit;
        }
        out[i] = (uint8_t)x;
        b = a;
        a = (uint8_t)x;
    }
    return !dec.eof_error;
}

// LZ compression of the DEFLATE literal byte stream with entropy-coded
// residual literals.  The parse catches cross-member repeated text that the
// literal-only byte stream still contains; the residuals are then bit-coded
// instead of stored raw.
static std::vector<uint8_t> nctr_lzbit_compress(const std::vector<uint8_t> &raw) {
    if (raw.empty() || raw.size() > 0xffffffffu) return {};
    const uint32_t len = (uint32_t)raw.size();
    std::vector<LzToken> tokens = lz_parse_block(raw.data(), len, 64);
    std::vector<uint8_t> token_bits;
    lz_encode_tokens(tokens, token_bits);

    std::vector<uint8_t> literals;
    literals.reserve(len / 2 + 16);
    uint32_t pos = 0;
    for (const LzToken &t : tokens) {
        if (t.lit > len - pos || t.len > len - pos - t.lit || t.dist == 0 || t.dist > pos + t.lit) return {};
        literals.insert(literals.end(), raw.begin() + pos, raw.begin() + pos + t.lit);
        pos += t.lit + t.len;
    }
    literals.insert(literals.end(), raw.begin() + pos, raw.end());
    std::vector<uint8_t> lit_bits;
    nctr_abit_encode(literals.data(), literals.size(), lit_bits);

    std::vector<uint8_t> out;
    out.reserve(16 + token_bits.size() + lit_bits.size());
    out.push_back(1);
    write_uleb128_u32(out, (uint32_t)tokens.size());
    write_uleb128_u32(out, (uint32_t)token_bits.size());
    write_uleb128_u32(out, (uint32_t)literals.size());
    out.insert(out.end(), token_bits.begin(), token_bits.end());
    out.insert(out.end(), lit_bits.begin(), lit_bits.end());
    return out;
}

static bool nctr_lzbit_decompress(const uint8_t *in, size_t in_len, uint8_t *out, uint32_t raw_len) {
    if (in_len < 4 || in[0] != 1) return false;
    const uint8_t *p = in + 1;
    const uint8_t *end = in + in_len;
    uint32_t nmatch = 0, token_len = 0, literal_len = 0;
    if (!read_uleb128_u32(p, end, nmatch) || !read_uleb128_u32(p, end, token_len) ||
        !read_uleb128_u32(p, end, literal_len) || token_len > (size_t)(end - p)) return false;
    std::vector<LzToken> tokens;
    if (!lz_decode_tokens(p, token_len, nmatch, tokens)) return false;
    p += token_len;
    const size_t lit_comp_len = (size_t)(end - p);
    std::vector<uint8_t> literals(literal_len);
    if (!nctr_abit_decode(p, lit_comp_len, literals.data(), literal_len)) return false;
    return lz_reconstruct_tokens(tokens, literals.data(), literal_len, out, raw_len);
}

// Stream codecs inside the NCTR container lane.  Exact sizes are known before
// selection, so incompressible bitplanes fall back to byte-exact storage rather
// than expanding.
enum NctrStreamCodec : uint8_t {
    NCTR_CODEC_STORE = 0,
    NCTR_CODEC_PPM = 1,
    NCTR_CODEC_LZFAST = 2,
    NCTR_CODEC_ABIT = 3,
    NCTR_CODEC_LZBIT = 4,
    NCTR_CODEC_SYM5 = 5,
    NCTR_CODEC_ABIT3 = 6
};


// ---------------------------------------------------------------------------
// Universal whole-container NCTR v5 (GZIP / multi-member GZIP / ZLIB / PNG)
// ---------------------------------------------------------------------------
enum FastContainerKind : uint8_t {
    FAST_KIND_ZIP = 0,
    FAST_KIND_GZIP = 1,
    FAST_KIND_ZLIB = 2,
    FAST_KIND_PNG = 3,
};

struct FastNctrMember {
    uint32_t csize = 0;
    uint32_t usize = 0;
    nctrdef::ParsedDeflate pd;
};

struct FastNctrFragment {
    uint32_t member = 0;
    uint32_t outer_pos = 0;
    uint32_t size = 0;
};

struct FastContainerScan {
    FastContainerKind kind = FAST_KIND_ZIP;
    std::vector<FastNctrMember> members;
    std::vector<FastNctrFragment> fragments;
};

static bool fast_validate_parse_exact(const uint8_t *in, size_t len, size_t off,
                                      nctrdef::ParsedDeflate &pd, uint32_t need_csize) {
    if (!pd.blocks.empty() && pd.uncompressed_size <= 0xffffffffu && pd.compressed_size == need_csize) {
        std::vector<uint8_t> re;
        if (!nctrdef::reencode_deflate(pd, re) || re.size() != need_csize || off + need_csize > len ||
            std::memcmp(re.data(), in + off, need_csize) != 0) return false;
        return true;
    }
    return false;
}

static bool scan_gzip_container_fast(const uint8_t *in, size_t len, FastContainerScan &out) {
    if (len < 18 || in[0] != 0x1f || in[1] != 0x8b) return false;
    FastContainerScan sc;
    sc.kind = FAST_KIND_GZIP;
    size_t pos = 0;
    while (pos < len) {
        if (len - pos < 18 || in[pos] != 0x1f || in[pos + 1] != 0x8b || in[pos + 2] != 8) return false;
        const size_t member_start = pos;
        const uint8_t flg = in[pos + 3];
        if (flg & 0xe0u) return false;
        size_t hp = pos + 10;
        if (flg & 4u) {
            if (hp + 2 > len) return false;
            const uint32_t xlen = zip_le16(in + hp);
            hp += 2;
            if (xlen > len - hp) return false;
            hp += xlen;
        }
        if (flg & 8u) {
            while (hp < len && in[hp]) ++hp;
            if (hp >= len) return false;
            ++hp;
        }
        if (flg & 16u) {
            while (hp < len && in[hp]) ++hp;
            if (hp >= len) return false;
            ++hp;
        }
        if (flg & 2u) {
            if (hp + 2 > len) return false;
            const uint32_t hcrc = nctrdef::crc32_compute(in + member_start, hp - member_start) & 0xffffu;
            if (hcrc != zip_le16(in + hp)) return false;
            hp += 2;
        }
        nctrdef::ParsedDeflate pd;
        if (!nctrdef::parse_deflate_prefix(in + hp, len - hp, pd) || pd.compressed_size > 0xffffffffu ||
            pd.uncompressed_size > 0xffffffffu) return false;
        const uint32_t csize = (uint32_t)pd.compressed_size;
        const uint32_t usize = (uint32_t)pd.uncompressed_size;
        if (!fast_validate_parse_exact(in, len, hp, pd, csize)) return false;
        if (hp + csize + 8 > len) return false;
        uint32_t crc = 0, adler = 0;
        if (!nctrdef::parsed_output_stats(pd, crc, adler) ||
            zip_le32(in + hp + csize) != crc ||
            zip_le32(in + hp + csize + 4) != (uint32_t)usize) return false;
        FastNctrMember m;
        m.csize = csize;
        m.usize = usize;
        m.pd = std::move(pd);
        const uint32_t mi = (uint32_t)sc.members.size();
        sc.members.push_back(std::move(m));
        sc.fragments.push_back({mi, (uint32_t)hp, csize});
        pos = hp + csize + 8;
    }
    if (pos != len || sc.members.empty()) return false;
    out = std::move(sc);
    return true;
}

static bool scan_zlib_prefix_fast(const uint8_t *in, size_t len, nctrdef::ParsedDeflate &pd,
                                  uint32_t &consumed, uint32_t &deflate_off, bool validate_adler) {
    if (len < 6) return false;
    const uint8_t cmf = in[0], flg = in[1];
    if ((cmf & 15u) != 8u || (cmf >> 4) > 7u || ((unsigned)cmf * 256u + flg) % 31u) return false;
    const bool fdict = (flg & 32u) != 0;
    deflate_off = 2u + (fdict ? 4u : 0u);
    if (deflate_off >= len) return false;
    const bool okparse = fdict ? nctrdef::parse_deflate_prefix_with_dict(in + deflate_off, len - deflate_off, pd)
                               : nctrdef::parse_deflate_prefix(in + deflate_off, len - deflate_off, pd);
    if (!okparse || pd.compressed_size > 0xffffffffu || pd.uncompressed_size > 0xffffffffu) return false;
    const uint64_t end = (uint64_t)deflate_off + pd.compressed_size + 4;
    if (end > len) return false;
    if (validate_adler) {
        uint32_t crc = 0, adler = 0;
        if (!nctrdef::parsed_output_stats(pd, crc, adler)) return false;
        if (png_be32(in + deflate_off + pd.compressed_size) != adler) return false;
    }
    consumed = (uint32_t)end;
    return true;
}

static bool scan_zlib_container_fast(const uint8_t *in, size_t len, FastContainerScan &out) {
    nctrdef::ParsedDeflate pd;
    uint32_t consumed = 0, doff = 0;
    if (!scan_zlib_prefix_fast(in, len, pd, consumed, doff, true) || consumed != len) return false;
    const uint32_t csize = (uint32_t)pd.compressed_size;
    std::vector<uint8_t> re;
    if (!nctrdef::reencode_deflate(pd, re) || re.size() != csize ||
        std::memcmp(re.data(), in + doff, csize) != 0) return false;
    FastContainerScan sc;
    sc.kind = FAST_KIND_ZLIB;
    FastNctrMember m;
    m.csize = csize;
    m.usize = (uint32_t)pd.uncompressed_size;
    m.pd = std::move(pd);
    sc.members.push_back(std::move(m));
    sc.fragments.push_back({0, doff, csize});
    out = std::move(sc);
    return true;
}

static bool scan_png_container_fast(const uint8_t *in, size_t len, FastContainerScan &out) {
    static constexpr uint8_t sig[8] = {137, 80, 78, 71, 13, 10, 26, 10};
    if (len < 8 + 25 || std::memcmp(in, sig, 8) != 0) return false;
    size_t pos = 8;
    bool seen_ihdr = false, seen_iend = false;
    uint32_t width = 0, height = 0;
    uint8_t depth = 0, color = 0, compression = 0, filter = 0, interlace = 0;
    std::vector<std::pair<uint32_t, uint32_t>> idats; // payload pos, size
    while (pos + 12 <= len && !seen_iend) {
        const uint32_t clen = png_be32(in + pos);
        if (clen > len - pos - 12) return false;
        const uint8_t *typep = in + pos + 4;
        const uint8_t *payload = in + pos + 8;
        const uint32_t want_crc = png_be32(in + pos + 8 + clen);
        uint32_t crc = nctrdef::crc32_update(0, typep, 4);
        crc = nctrdef::crc32_update(crc, payload, clen);
        if (crc != want_crc) return false;
        if (!seen_ihdr) {
            if (std::memcmp(typep, "IHDR", 4) != 0 || clen != 13) return false;
            width = png_be32(payload);
            height = png_be32(payload + 4);
            depth = payload[8];
            color = payload[9];
            compression = payload[10];
            filter = payload[11];
            interlace = payload[12];
            if (!width || !height || compression || filter || interlace > 1) return false;
            const bool valid_cd = (color == 0 && (depth == 1 || depth == 2 || depth == 4 || depth == 8 || depth == 16)) ||
                                  (color == 2 && (depth == 8 || depth == 16)) ||
                                  (color == 3 && (depth == 1 || depth == 2 || depth == 4 || depth == 8)) ||
                                  (color == 4 && (depth == 8 || depth == 16)) ||
                                  (color == 6 && (depth == 8 || depth == 16));
            if (!valid_cd) return false;
            seen_ihdr = true;
        } else if (std::memcmp(typep, "IDAT", 4) == 0) {
            if (clen) idats.push_back({(uint32_t)(pos + 8), clen});
        } else if (std::memcmp(typep, "IEND", 4) == 0) {
            if (clen != 0) return false;
            seen_iend = true;
        }
        pos += 12u + clen;
    }
    if (!seen_ihdr || !seen_iend || pos != len || idats.empty()) return false;

    std::vector<uint8_t> zdata;
    size_t ztot = 0;
    for (const auto &x : idats) ztot += x.second;
    if (ztot > 0xffffffffu) return false;
    zdata.reserve(ztot);
    for (const auto &x : idats) zdata.insert(zdata.end(), in + x.first, in + x.first + x.second);
    nctrdef::ParsedDeflate pd;
    uint32_t consumed = 0, doff = 0;
    if (!scan_zlib_prefix_fast(zdata.data(), zdata.size(), pd, consumed, doff, true) || consumed != zdata.size()) return false;

    // Validate non-interlaced scanline dimensions using the reconstructed output.
    if (!interlace) {
        unsigned channels = color == 0 ? 1u : color == 2 ? 3u : color == 3 ? 1u : color == 4 ? 2u : 4u;
        const uint64_t rowbytes = ((uint64_t)width * channels * depth + 7u) / 8u;
        const uint64_t expect = (rowbytes + 1u) * height;
        if (expect != pd.uncompressed_size) return false;
    }

    const uint32_t csize = (uint32_t)pd.compressed_size;
    if (csize + doff > ztot) return false;
    std::vector<uint8_t> re;
    if (!nctrdef::reencode_deflate(pd, re) || re.size() != csize ||
        std::memcmp(re.data(), zdata.data() + doff, csize) != 0) return false;

    FastContainerScan sc;
    sc.kind = FAST_KIND_PNG;
    FastNctrMember m;
    m.csize = csize;
    m.usize = (uint32_t)pd.uncompressed_size;
    m.pd = std::move(pd);
    sc.members.push_back(std::move(m));

    uint64_t logical = 0;
    uint64_t need_end = (uint64_t)doff + csize;
    for (const auto &x : idats) {
        uint32_t p = x.first, left = x.second;
        const uint64_t chunk_zbeg = logical;
        // Pieces before the DEFLATE payload are header/trailer bytes and are not fragments.
        uint64_t piece_zpos = chunk_zbeg;
        uint64_t abs_end = chunk_zbeg + left;
        if (abs_end > doff && piece_zpos < need_end) {
            uint64_t take_beg = std::max<uint64_t>(piece_zpos, doff);
            uint64_t take_end = std::min<uint64_t>(abs_end, need_end);
            if (take_end > take_beg) {
                uint32_t outer = p + (uint32_t)(take_beg - piece_zpos);
                uint32_t sz = (uint32_t)(take_end - take_beg);
                sc.fragments.push_back({0, outer, sz});
            }
        }
        logical += left;
    }
    uint32_t fragbytes = 0;
    for (const auto &f : sc.fragments) fragbytes += f.size;
    if (fragbytes != csize) return false;
    out = std::move(sc);
    return true;
}

// Append one parsed member using the normalized v4 match representation.
static bool fast_append_parsed_member(const nctrdef::ParsedDeflate &pd, NctrStreamSet &ns,
                                      std::vector<uint8_t> &ctrl, std::vector<uint8_t> &litrun,
                                      NctrPackBits &lenx, NctrPackBits &clx) {
    write_uleb128_u32(ctrl, (uint32_t)pd.blocks.size());
    ctrl.push_back(pd.trailing_pad_count);
    ctrl.push_back(pd.trailing_pad_bits);
    std::vector<uint8_t> &lensym = ns.s[NCTR_LENSYM];
    std::vector<uint8_t> &distsym = ns.s[NCTR_DISTSYM];
    std::vector<uint8_t> &disthi = ns.s[NCTR_DISTX];
    std::vector<uint8_t> &lits = ns.s[NCTR_LIT];
    std::vector<uint8_t> &clsym = ns.s[NCTR_CLSYM];
    std::vector<uint8_t> &stored = ns.s[NCTR_STORED];
    for (const nctrdef::NctrDeflateBlock &blk : pd.blocks) {
        ctrl.push_back(blk.type);
        if (blk.type == 0) {
            write_uleb128_u32(ctrl, blk.stored_len);
            ctrl.push_back(blk.stored_pad_count);
            ctrl.push_back(blk.stored_pad_bits);
            stored.insert(stored.end(), blk.stored_payload.begin(), blk.stored_payload.end());
            continue;
        }
        if (blk.type == 2) {
            ctrl.push_back((uint8_t)(blk.hlit - 257));
            ctrl.push_back((uint8_t)(blk.hdist - 1));
            ctrl.push_back((uint8_t)(blk.hclen - 4));
            for (unsigned i = 0; i < blk.hclen; ++i) ctrl.push_back(blk.cl_code_lengths[nctrdef::detail::CL_ORDER[i]]);
            write_uleb128_u32(ctrl, (uint32_t)blk.cl_tokens.size());
            for (const nctrdef::NctrCodeLengthToken &ctok : blk.cl_tokens) {
                clsym.push_back(ctok.sym);
                clx.write(ctok.extra, nctrdef::detail::cl_extra_bits(ctok.sym));
            }
        }
        uint32_t nmatch = 0;
        for (const nctrdef::NctrDeflateToken &t : blk.tokens) nmatch += t.kind != 0;
        write_uleb128_u32(ctrl, nmatch);
        uint32_t run = 0;
        auto flush_run = [&]() {
            write_uleb128_u32(litrun, run);
            run = 0;
        };
        for (const nctrdef::NctrDeflateToken &t : blk.tokens) {
            if (!t.kind) {
                ++run;
                lits.push_back(t.literal);
                continue;
            }
            uint16_t canon_len_sym = 0, canon_dist_extra = 0;
            uint8_t canon_len_extra = 0, canon_dist_sym = 0;
            if (!nctr_length_canonical(t.length, canon_len_sym, canon_len_extra) ||
                !nctr_dist_canonical(t.distance, canon_dist_sym, canon_dist_extra) ||
                canon_len_sym != t.len_sym || canon_len_extra != t.len_extra ||
                canon_dist_sym != t.dist_sym || canon_dist_extra != t.dist_extra) return false;
            flush_run();
            lensym.push_back((uint8_t)(t.len_sym - 257));
            lenx.write(t.len_extra, nctrdef::detail::LENGTH_EXTRA_BITS[t.len_sym - 257]);
            distsym.push_back((uint8_t)(t.distance & 0xffu));
            disthi.push_back((uint8_t)(t.distance >> 8));
        }
        write_uleb128_u32(litrun, run);
    }
    return true;
}


// Central-directory-backed ZIP scanner used by the universal v5 lane for
// streaming bit-3 archives and ZIP64 metadata.  Unlike the v4 fast ZIP lane it
// deliberately does not try to deduplicate central/local metadata; those bytes
// simply remain in the skeleton.  Its job is only to establish byte-exact
// DEFLATE payload extents when local headers do not carry trustworthy sizes.
static bool scan_zip_container_fast(const uint8_t *in, size_t len, FastContainerScan &out) {
    if (len < 22) return false;
    size_t search_begin = len > (size_t)22 + 65535 ? len - 22 - 65535 : 0;
    size_t eocd = SIZE_MAX;
    for (size_t pos = len - 22;; --pos) {
        if (zip_le32(in + pos) == 0x06054b50u) {
            const uint32_t comment_len = zip_le16(in + pos + 20);
            if (pos + 22u + comment_len == len) {
                eocd = pos;
                break;
            }
        }
        if (pos == search_begin) break;
    }
    if (eocd == SIZE_MAX) return false;
    uint16_t disk = zip_le16(in + eocd + 4);
    uint16_t cd_disk = zip_le16(in + eocd + 6);
    uint64_t entries_disk = zip_le16(in + eocd + 8);
    uint64_t entries_total = zip_le16(in + eocd + 10);
    uint64_t cd_size = zip_le32(in + eocd + 12);
    uint64_t cd_off = zip_le32(in + eocd + 16);
    if (disk || cd_disk || entries_disk != entries_total) return false;

    if (cd_off == 0xffffffffu || cd_size == 0xffffffffu || entries_total == 0xffffu) {
        if (eocd < 20 || zip_le32(in + eocd - 20) != 0x07064b50u) return false;
        const uint64_t z64off = zip_le64(in + eocd - 20 + 8);
        if (z64off + 56 > len || zip_le32(in + z64off) != 0x06064b50u) return false;
        if (zip_le32(in + z64off + 16) || zip_le32(in + z64off + 20)) return false;
        entries_total = zip_le64(in + z64off + 32);
        cd_size = zip_le64(in + z64off + 40);
        cd_off = zip_le64(in + z64off + 48);
    }
    if (!entries_total || entries_total > 100000 || cd_off >= len || cd_size > len - cd_off ||
        cd_off + cd_size > eocd) return false;

    struct CentralEntry {
        uint64_t lho = 0, csize = 0, usize = 0;
        uint16_t flags = 0, method = 0;
    };
    std::vector<CentralEntry> ces;
    ces.reserve((size_t)entries_total);
    size_t cp = (size_t)cd_off;
    for (uint64_t ei = 0; ei < entries_total; ++ei) {
        if (cp + 46 > len || zip_le32(in + cp) != 0x02014b50u) return false;
        CentralEntry ce;
        ce.flags = zip_le16(in + cp + 8);
        ce.method = zip_le16(in + cp + 10);
        ce.csize = zip_le32(in + cp + 20);
        ce.usize = zip_le32(in + cp + 24);
        const uint32_t nl = zip_le16(in + cp + 28);
        const uint32_t xl = zip_le16(in + cp + 30);
        const uint32_t cl = zip_le16(in + cp + 32);
        ce.lho = zip_le32(in + cp + 42);
        const size_t xp = cp + 46 + nl;
        const size_t xe = xp + xl;
        if (xe + cl > len) return false;
        bool need_usize = ce.usize == 0xffffffffu;
        bool need_csize = ce.csize == 0xffffffffu;
        bool need_lho = ce.lho == 0xffffffffu;
        size_t xq = xp;
        while (xq + 4 <= xe) {
            const uint16_t tag = zip_le16(in + xq);
            const uint16_t sz = zip_le16(in + xq + 2);
            xq += 4;
            if (sz > xe - xq) return false;
            if (tag == 1) {
                size_t zp = xq;
                if (need_usize && sz >= (size_t)(zp - xq) + 8) {
                    ce.usize = zip_le64(in + zp); zp += 8; need_usize = false;
                }
                if (need_csize && sz >= (size_t)(zp - xq) + 8) {
                    ce.csize = zip_le64(in + zp); zp += 8; need_csize = false;
                }
                if (need_lho && sz >= (size_t)(zp - xq) + 8) {
                    ce.lho = zip_le64(in + zp); zp += 8; need_lho = false;
                }
            }
            xq += sz;
        }
        if (need_usize || need_csize || need_lho || ce.lho >= len || ce.csize > len) return false;
        ces.push_back(ce);
        cp = xe + cl;
    }
    if (cp != (size_t)cd_off + cd_size) return false;
    std::sort(ces.begin(), ces.end(), [](const CentralEntry &a, const CentralEntry &b) { return a.lho < b.lho; });

    FastContainerScan sc;
    sc.kind = FAST_KIND_ZIP;
    std::vector<uint8_t> trial;
    uint64_t total_deflate = 0;
    uint64_t previous_end = 0;
    for (const CentralEntry &ce : ces) {
        if (ce.lho + 30 > len || zip_le32(in + ce.lho) != 0x04034b50u) return false;
        if (ce.lho < previous_end) return false;
        const uint32_t nl = zip_le16(in + ce.lho + 26);
        const uint32_t xl = zip_le16(in + ce.lho + 28);
        const uint64_t payload = ce.lho + 30u + nl + xl;
        if (payload > len || ce.csize > len - payload || payload + ce.csize > eocd) return false;
        if (ce.method == 8 && ce.csize && ce.csize <= 0xffffffffu && ce.usize <= 0xffffffffu) {
            nctrdef::ParsedDeflate pd;
            const size_t csz = (size_t)ce.csize;
            if (!nctrdef::parse_deflate(in + payload, csz, pd) || pd.uncompressed_size != ce.usize ||
                !nctrdef::reencode_deflate(pd, trial) || trial.size() != csz ||
                std::memcmp(trial.data(), in + payload, csz) != 0) return false;
            FastNctrMember m;
            m.csize = (uint32_t)csz;
            m.usize = (uint32_t)ce.usize;
            m.pd = std::move(pd);
            const uint32_t mi = (uint32_t)sc.members.size();
            sc.members.push_back(std::move(m));
            sc.fragments.push_back({mi, (uint32_t)payload, (uint32_t)csz});
            total_deflate += csz;
        } else if (ce.method != 0) {
            return false;
        }
        // The end of this logical record is not just payload+csize for bit-3
        // entries: the descriptor belongs to the inter-fragment skeleton gap.
        // For overlap validation use the next local header/central directory,
        // so only remember the compressed payload end here.
        previous_end = std::max(previous_end, payload + ce.csize);
    }
    if (sc.members.empty() || total_deflate < 16) return false;
    out = std::move(sc);
    return true;
}

static bool scan_universal_container_fast(const uint8_t *in, size_t len, FastContainerScan &out) {
    return scan_zip_container_fast(in, len, out) || scan_png_container_fast(in, len, out) ||
           scan_gzip_container_fast(in, len, out) || scan_zlib_container_fast(in, len, out);
}

static bool build_universal_nctr_streams(const uint8_t *in, uint32_t len, NctrStreamSet &ns) {
    FastContainerScan sc;
    if (!scan_universal_container_fast(in, len, sc) || sc.members.empty() || len < 16) return false;
    std::vector<uint8_t> &skel = ns.s[NCTR_SKELETON];
    std::vector<uint8_t> &ctrl = ns.s[NCTR_CTRL];
    std::vector<uint8_t> &litrun = ns.s[NCTR_LITRUN];
    std::vector<uint8_t> &stored = ns.s[NCTR_STORED];
    NctrPackBits lenx, clx;

    std::vector<std::vector<uint8_t>> member_payloads(sc.members.size());
    for (const FastNctrFragment &f : sc.fragments) {
        if (f.member >= sc.members.size() || f.outer_pos >= len || f.size > len - f.outer_pos) return false;
        std::vector<uint8_t> &dst = member_payloads[f.member];
        dst.insert(dst.end(), in + f.outer_pos, in + f.outer_pos + f.size);
    }
    for (size_t mi = 0; mi < sc.members.size(); ++mi) {
        if (member_payloads[mi].size() != sc.members[mi].csize) return false;
    }

    ctrl.push_back((uint8_t)sc.kind);
    write_uleb128_u32(ctrl, (uint32_t)sc.members.size());
    write_uleb128_u32(ctrl, (uint32_t)sc.fragments.size());
    std::vector<uint8_t> predictive_output;
    for (size_t mi = 0; mi < sc.members.size(); ++mi) {
        const FastNctrMember &m = sc.members[mi];
        write_uleb128_u32(ctrl, m.csize);
        write_uleb128_u32(ctrl, m.usize);
        uint8_t predictive_preset = 0;
        const bool predictive = nctr_try_predictive_member(member_payloads[mi].data(), member_payloads[mi].size(),
                                                         m.pd, predictive_output, predictive_preset);
        ctrl.push_back(predictive ? 1 : 0);
        if (predictive) {
            ctrl.push_back(predictive_preset);
            stored.insert(stored.end(), predictive_output.begin(), predictive_output.end());
            continue;
        }
        if (!fast_append_parsed_member(m.pd, ns, ctrl, litrun, lenx, clx)) return false;
    }

    uint32_t cursor = 0;
    for (const FastNctrFragment &f : sc.fragments) {
        if (f.outer_pos < cursor || f.outer_pos >= len || f.size > len - f.outer_pos) return false;
        write_uleb128_u32(ctrl, f.member);
        write_uleb128_u32(ctrl, f.outer_pos - cursor);
        write_uleb128_u32(ctrl, f.size);
        if (f.outer_pos > cursor) skel.insert(skel.end(), in + cursor, in + f.outer_pos);
        cursor = f.outer_pos + f.size;
    }
    if (cursor < len) skel.insert(skel.end(), in + cursor, in + len);
    ns.s[NCTR_LENX] = std::move(lenx.out);
    ns.s[NCTR_CLX] = std::move(clx.out);
    uint64_t total_deflate = 0;
    for (const FastNctrMember &m : sc.members) total_deflate += m.csize;
    return total_deflate >= 16;
}

static void nctr_compress_one_stream(unsigned stream_id, const std::vector<uint8_t> &raw,
                                     std::vector<uint8_t> &comp, uint8_t &codec) {
    if (raw.empty()) {
        comp.clear();
        codec = NCTR_CODEC_STORE;
        return;
    }
    size_t best_size = raw.size();
    codec = NCTR_CODEC_STORE;
    comp.clear();

    if (raw.size() >= 32 && raw.size() <= 0xffffffffu) {
        // Dense extra-bit planes are already bit-packed.  PPMd is both slower
        // and usually worse on them, while the byte-aligned LZ lane catches
        // occasional long-period distance patterns at very low cost.  The
        // symbolic/textual streams have the opposite profile, so avoid paying
        // for a predictable-losing LZ pass there.
        if (stream_id == NCTR_LIT) {
            std::vector<uint8_t> lb = nctr_lzbit_compress(raw);
            if (!lb.empty() && lb.size() < best_size) {
                best_size = lb.size();
                comp = std::move(lb);
                codec = NCTR_CODEC_LZBIT;
            }
        } else if (stream_id == NCTR_LENSYM) {
            std::vector<uint8_t> ab;
            nctr_sym5_encode(raw.data(), raw.size(), ab);
            if (ab.size() < best_size) {
                best_size = ab.size();
                comp = std::move(ab);
                codec = NCTR_CODEC_SYM5;
            }
        } else if (stream_id == NCTR_DISTX || stream_id == NCTR_LITRUN) {
            // Exact distance high bytes and literal-run varints are byte-wide
            // categorical streams rather than five-bit DEFLATE alphabet symbols.
            std::vector<uint8_t> ab;
            nctr_abit_encode(raw.data(), raw.size(), ab);
            if (ab.size() < best_size) {
                best_size = ab.size();
                comp = std::move(ab);
                codec = NCTR_CODEC_ABIT;
            }
        } else if (stream_id == NCTR_DISTSYM) {
            // Distance low bytes have strong positional repetition but their
            // residual literals remain entropy-codable, unlike the skeleton.
            std::vector<uint8_t> lb = nctr_lzbit_compress(raw);
            if (!lb.empty() && lb.size() < best_size) {
                best_size = lb.size();
                comp = std::move(lb);
                codec = NCTR_CODEC_LZBIT;
            }
        }
        const bool dense_bits = stream_id == NCTR_LENX;
        const bool fast_symbolic = stream_id == NCTR_LIT || stream_id == NCTR_LENSYM ||
                                   stream_id == NCTR_DISTSYM || stream_id == NCTR_DISTX;
        const bool try_lz = !fast_symbolic && (dense_bits || stream_id == NCTR_SKELETON || stream_id == NCTR_STORED);
        const bool try_ppm = !dense_bits && !fast_symbolic && stream_id != NCTR_DISTSYM;
        if (try_lz) {
            std::vector<uint8_t> lz = compress_lz_fast_block(raw.data(), (uint32_t)raw.size());
            if (!lz.empty() && lz.size() < best_size) {
                best_size = lz.size();
                comp = std::move(lz);
                codec = NCTR_CODEC_LZFAST;
            }
        }
        if (try_ppm) {
            std::vector<uint8_t> ppm = compress_ppm_block(raw.data(), (uint32_t)raw.size());
            if (!ppm.empty() && ppm.size() < best_size) {
                best_size = ppm.size();
                comp = std::move(ppm);
                codec = NCTR_CODEC_PPM;
            }
        }
    }
    if (codec == NCTR_CODEC_STORE) comp = raw;
}

static bool nctr_decompress_one_stream(const uint8_t *in, size_t in_len, uint8_t codec,
                                       std::vector<uint8_t> &raw, uint32_t raw_len) {
    raw.assign(raw_len, 0);
    if (codec == NCTR_CODEC_STORE) {
        if (in_len != raw_len) return false;
        if (raw_len) std::memcpy(raw.data(), in, raw_len);
        return true;
    }
    if (codec == NCTR_CODEC_LZFAST)
        return decompress_lz_fast_block(in, in_len, raw.data(), raw_len);
    if (codec == NCTR_CODEC_PPM)
        return decompress_ppm_block(in, in_len, raw.data(), raw_len);
    if (codec == NCTR_CODEC_ABIT)
        return nctr_abit_decode(in, in_len, raw.data(), raw_len);
    if (codec == NCTR_CODEC_LZBIT)
        return nctr_lzbit_decompress(in, in_len, raw.data(), raw_len);
    if (codec == NCTR_CODEC_SYM5)
        return nctr_sym5_decode(in, in_len, raw.data(), raw_len);
    if (codec == NCTR_CODEC_ABIT3)
        return nctr_abit3_decode(in, in_len, raw.data(), raw_len);
    return false;
}

static std::vector<uint8_t> compress_ziprecomp_mid(const uint8_t *in, uint32_t len) {
    NctrStreamSet ns;
    uint64_t exact_entries = 0, exact_compressed = 0;
    const bool zip_mode = zip_build_nctr_streams(in, len, ns, &exact_entries, &exact_compressed);
    if (!zip_mode && !build_universal_nctr_streams(in, len, ns)) return {};

    std::array<std::vector<uint8_t>, NCTR_STREAM_COUNT> comp;
    std::array<uint8_t, NCTR_STREAM_COUNT> codecs{};
    uint32_t mask = 0;
    for (unsigned i = 0; i < NCTR_STREAM_COUNT; ++i)
        if (!ns.s[i].empty()) mask |= 1u << i;

    const int threads = std::max(1, g_runtime_threads.load());
    std::atomic<uint32_t> next{0};
    auto worker = [&]() {
        for (;;) {
            const uint32_t i = next.fetch_add(1);
            if (i >= NCTR_STREAM_COUNT) break;
            if (mask & (1u << i)) nctr_compress_one_stream(i, ns.s[i], comp[i], codecs[i]);
        }
    };
    if (threads <= 1) {
        worker();
    } else {
        const int nw = std::min<int>(threads, NCTR_STREAM_COUNT);
        std::vector<std::thread> pool;
        pool.reserve(nw);
        for (int i = 0; i < nw; ++i) pool.emplace_back(worker);
        for (std::thread &th : pool) th.join();
    }

    size_t total = 8;
    for (unsigned i = 0; i < NCTR_STREAM_COUNT; ++i) {
        if (!(mask & (1u << i))) continue;
        total += uleb128_size_u32((uint32_t)ns.s[i].size()) + uleb128_size_u32((uint32_t)comp[i].size()) + 1 + comp[i].size();
    }
    if (total > 0xffffffffu) return {};
    std::vector<uint8_t> out;
    out.reserve(total);
    out.push_back(zip_mode ? 6 : 7); // v6 ZIP streams; v7 universal whole-container streams (predictive-capable)
    write_uleb128_u32(out, mask);
    for (unsigned i = 0; i < NCTR_STREAM_COUNT; ++i) {
        if (!(mask & (1u << i))) continue;
        write_uleb128_u32(out, (uint32_t)ns.s[i].size());
        write_uleb128_u32(out, (uint32_t)comp[i].size());
        out.push_back(codecs[i]);
    }
    for (unsigned i = 0; i < NCTR_STREAM_COUNT; ++i) {
        if (!(mask & (1u << i))) continue;
        out.insert(out.end(), comp[i].begin(), comp[i].end());
    }
    return out;
}

static bool nctr_rebuild_code_lengths(const std::vector<nctrdef::NctrCodeLengthToken> &tokens,
                                      unsigned total,
                                      std::vector<uint8_t> &lens) {
    lens.clear();
    lens.reserve(total);
    for (const nctrdef::NctrCodeLengthToken &ct : tokens) {
        if (ct.sym <= 15) {
            lens.push_back(ct.sym);
        } else {
            unsigned rep = 0;
            uint8_t val = 0;
            if (ct.sym == 16) {
                if (lens.empty()) return false;
                rep = 3u + ct.extra;
                val = lens.back();
            } else if (ct.sym == 17) {
                rep = 3u + ct.extra;
            } else if (ct.sym == 18) {
                rep = 11u + ct.extra;
            } else {
                return false;
            }
            if (rep > total - lens.size()) return false;
            for (unsigned r = 0; r < rep; ++r) lens.push_back(val);
        }
    }
    return lens.size() == total;
}


// Replay the universal v5 control stream after the independent byte streams
// have been decompressed.  Unlike ZIP v4 there is no container-specific local
// header model here: all non-DEFLATE bytes live verbatim in the skeleton and
// only byte-exact fragment placement is modeled.
static bool decompress_universal_nctr_streams(const std::array<std::vector<uint8_t>, NCTR_STREAM_COUNT> &ss,
                                              uint8_t *out, uint32_t raw_len, bool predictive_capable) {
    const std::vector<uint8_t> &skel = ss[NCTR_SKELETON];
    const std::vector<uint8_t> &ctrl = ss[NCTR_CTRL];
    const std::vector<uint8_t> &litrun = ss[NCTR_LITRUN];
    const std::vector<uint8_t> &lits = ss[NCTR_LIT];
    const std::vector<uint8_t> &lensym = ss[NCTR_LENSYM];
    const std::vector<uint8_t> &distsym = ss[NCTR_DISTSYM];
    const std::vector<uint8_t> &disthi = ss[NCTR_DISTX];
    const std::vector<uint8_t> &clsym = ss[NCTR_CLSYM];
    const std::vector<uint8_t> &stored = ss[NCTR_STORED];

    const uint8_t *cp = ctrl.data();
    const uint8_t *ce = cp + ctrl.size();
    const uint8_t *lp = litrun.data();
    const uint8_t *le = lp + litrun.size();
    if (cp >= ce) return false;
    const uint8_t kind = *cp++;
    if (kind > FAST_KIND_PNG) return false;
    uint32_t member_count = 0, fragment_count = 0;
    if (!read_uleb128_u32(cp, ce, member_count) || !member_count || member_count > 100000) return false;
    if (!read_uleb128_u32(cp, ce, fragment_count) || !fragment_count || fragment_count > 1000000) return false;

    size_t litpos = 0, lensympos = 0, distsympos = 0, disthipos = 0, clsympos = 0, storedpos = 0;
    NctrUnpackBits lenxb, clxb;
    lenxb.reset(ss[NCTR_LENX]);
    clxb.reset(ss[NCTR_CLX]);

    struct UniversalMemberTask {
        uint32_t csize = 0;
        nctrdef::ParsedDeflate pd;
        bool predictive = false;
        std::vector<uint8_t> predictive_payload;
    };
    std::vector<UniversalMemberTask> members;
    members.reserve(member_count);

    for (uint32_t mi = 0; mi < member_count; ++mi) {
        uint32_t csize = 0, usize = 0;
        if (!read_uleb128_u32(cp, ce, csize) || !read_uleb128_u32(cp, ce, usize) ||
            csize > raw_len || csize > 0x7fffffffu) return false;
        if (predictive_capable) {
            if (cp >= ce) return false;
            const uint8_t member_mode = *cp++;
            if (member_mode > 1) return false;
            if (member_mode == 1) {
                if (cp >= ce) return false;
                const uint8_t predictive_preset = *cp++;
                if (usize > NCTR_PREDICTIVE_MAX_OUTPUT || usize > stored.size() - storedpos) return false;
                UniversalMemberTask task;
                task.csize = csize;
                task.predictive = true;
                const uint8_t *predictive_bytes = usize ? stored.data() + storedpos : nullptr;
                if (!nctr_predictive_encode_bytes(predictive_bytes, usize, predictive_preset,
                                                  task.predictive_payload)) return false;
                storedpos += usize;
                if (task.predictive_payload.size() != csize) return false;
                members.push_back(std::move(task));
                continue;
            }
        }
        uint32_t nblocks = 0;
        if (!read_uleb128_u32(cp, ce, nblocks) || !nblocks || nblocks > 100000) return false;
        if ((size_t)(ce - cp) < 2) return false;
        nctrdef::ParsedDeflate pd;
        pd.trailing_pad_count = *cp++;
        pd.trailing_pad_bits = *cp++;
        if (pd.trailing_pad_count > 7) return false;
        pd.compressed_size = csize;
        uint64_t member_output = 0;

        for (uint32_t bi = 0; bi < nblocks; ++bi) {
            if (cp >= ce) return false;
            nctrdef::NctrDeflateBlock blk;
            blk.final = bi + 1 == nblocks;
            blk.type = *cp++;
            if (blk.type > 2) return false;
            if (blk.type == 0) {
                uint32_t slen = 0;
                if (!read_uleb128_u32(cp, ce, slen) || slen > 65535 || (size_t)(ce - cp) < 2) return false;
                blk.stored_len = (uint16_t)slen;
                blk.stored_pad_count = *cp++;
                blk.stored_pad_bits = *cp++;
                if (blk.stored_pad_count > 7 || slen > stored.size() - storedpos) return false;
                blk.stored_payload.assign(stored.begin() + storedpos, stored.begin() + storedpos + slen);
                storedpos += slen;
                member_output += slen;
                pd.blocks.push_back(std::move(blk));
                continue;
            }

            if (blk.type == 2) {
                if ((size_t)(ce - cp) < 3) return false;
                blk.hlit = (uint16_t)(*cp++ + 257);
                blk.hdist = (uint8_t)(*cp++ + 1);
                blk.hclen = (uint8_t)(*cp++ + 4);
                if (blk.hlit > nctrdef::NCTR_MAX_LITLEN_SYMBOLS || blk.hdist > nctrdef::NCTR_MAX_DIST_SYMBOLS ||
                    blk.hclen > nctrdef::NCTR_CL_SYMBOLS || (size_t)(ce - cp) < blk.hclen) return false;
                blk.cl_code_lengths.fill(0);
                for (unsigned ii = 0; ii < blk.hclen; ++ii) {
                    const uint8_t x = *cp++;
                    if (x > 7) return false;
                    blk.cl_code_lengths[nctrdef::detail::CL_ORDER[ii]] = x;
                }
                uint32_t ncl = 0;
                if (!read_uleb128_u32(cp, ce, ncl) || ncl > 4096) return false;
                blk.cl_tokens.reserve(ncl);
                for (uint32_t ci = 0; ci < ncl; ++ci) {
                    if (clsympos >= clsym.size()) return false;
                    nctrdef::NctrCodeLengthToken ct;
                    ct.sym = clsym[clsympos++];
                    if (ct.sym > 18) return false;
                    uint32_t x = 0;
                    if (!clxb.read(nctrdef::detail::cl_extra_bits(ct.sym), x) || x > 127) return false;
                    ct.extra = (uint8_t)x;
                    blk.cl_tokens.push_back(ct);
                }
                std::vector<uint8_t> all_lens;
                const unsigned total = (unsigned)blk.hlit + blk.hdist;
                if (!nctr_rebuild_code_lengths(blk.cl_tokens, total, all_lens)) return false;
                blk.litlen_lengths.fill(0);
                blk.dist_lengths.fill(0);
                for (unsigned ii = 0; ii < blk.hlit; ++ii) blk.litlen_lengths[ii] = all_lens[ii];
                for (unsigned ii = 0; ii < blk.hdist; ++ii) blk.dist_lengths[ii] = all_lens[(size_t)blk.hlit + ii];
                if (!blk.litlen_lengths[256]) return false;
            }

            uint32_t nmatch = 0;
            if (!read_uleb128_u32(cp, ce, nmatch) || nmatch > 16u * 1024 * 1024) return false;
            blk.tokens.reserve((size_t)nmatch * 2 + 8);
            for (uint32_t mi2 = 0; mi2 < nmatch; ++mi2) {
                uint32_t run = 0;
                if (!read_uleb128_u32(lp, le, run) || run > lits.size() - litpos) return false;
                for (uint32_t r = 0; r < run; ++r) {
                    nctrdef::NctrDeflateToken lt;
                    lt.kind = 0;
                    lt.literal = lits[litpos++];
                    blk.tokens.push_back(lt);
                }
                member_output += run;
                if (lensympos >= lensym.size() || distsympos >= distsym.size() || disthipos >= disthi.size()) return false;
                const uint32_t lsym = 257u + lensym[lensympos++];
                if (lsym > 285) return false;
                uint16_t lbase = 0;
                unsigned lebits = 0;
                uint32_t lex = 0;
                if (!nctrdef::detail::length_code_fields(lsym, lbase, lebits) ||
                    !lenxb.read(lebits, lex)) return false;
                const uint32_t mlen = (uint32_t)lbase + lex;
                const uint32_t mdist = (uint32_t)distsym[distsympos++] |
                                       ((uint32_t)disthi[disthipos++] << 8);
                uint16_t canon_len_sym = (uint16_t)lsym, canon_dist_extra = 0;
                uint8_t canon_len_extra = (uint8_t)lex, canon_dist_sym = 0;
                if (!nctr_dist_canonical(mdist, canon_dist_sym, canon_dist_extra)) return false;
                if (!mdist || mdist > member_output || mlen > 258 || mdist > 32768) return false;
                nctrdef::NctrDeflateToken mt;
                mt.kind = 1;
                mt.len_sym = canon_len_sym;
                mt.len_extra = canon_len_extra;
                mt.dist_sym = canon_dist_sym;
                mt.dist_extra = canon_dist_extra;
                mt.length = (uint16_t)mlen;
                mt.distance = (uint16_t)mdist;
                blk.tokens.push_back(mt);
                member_output += mlen;
            }
            uint32_t tailrun = 0;
            if (!read_uleb128_u32(lp, le, tailrun) || tailrun > lits.size() - litpos) return false;
            for (uint32_t r = 0; r < tailrun; ++r) {
                nctrdef::NctrDeflateToken lt;
                lt.kind = 0;
                lt.literal = lits[litpos++];
                blk.tokens.push_back(lt);
            }
            member_output += tailrun;
            pd.blocks.push_back(std::move(blk));
        }
        if (member_output != usize) return false;
        pd.uncompressed_size = member_output;
        UniversalMemberTask task;
        task.csize = csize;
        task.pd = std::move(pd);
        members.push_back(std::move(task));
    }

    if (lp != le || litpos != lits.size() || lensympos != lensym.size() ||
        distsympos != distsym.size() || disthipos != disthi.size() || clsympos != clsym.size() ||
        storedpos != stored.size() || !lenxb.finished() || !clxb.finished()) return false;

    std::vector<std::vector<uint8_t>> payloads(member_count);
    for (uint32_t i = 0; i < member_count; ++i) {
        if (members[i].predictive) {
            if (members[i].predictive_payload.size() != members[i].csize) return false;
            payloads[i] = std::move(members[i].predictive_payload);
        } else if (!nctrdef::reencode_deflate(members[i].pd, payloads[i]) || payloads[i].size() != members[i].csize) {
            return false;
        }
    }

    std::vector<uint64_t> member_used(member_count, 0);
    size_t sp = 0;
    uint64_t op = 0;
    for (uint32_t fi = 0; fi < fragment_count; ++fi) {
        uint32_t member = 0, gap = 0, sz = 0;
        if (!read_uleb128_u32(cp, ce, member) || !read_uleb128_u32(cp, ce, gap) ||
            !read_uleb128_u32(cp, ce, sz) || member >= member_count) return false;
        if (gap > skel.size() - sp || op + gap + sz > raw_len) return false;
        if (gap) {
            std::memcpy(out + op, skel.data() + sp, gap);
            sp += gap;
            op += gap;
        }
        if (sz > payloads[member].size() - member_used[member]) return false;
        if (sz) {
            std::memcpy(out + op, payloads[member].data() + member_used[member], sz);
            member_used[member] += sz;
            op += sz;
        }
    }
    if (cp != ce || sp > skel.size()) return false;
    const uint64_t tail = skel.size() - sp;
    if (op + tail != raw_len) return false;
    if (tail) std::memcpy(out + op, skel.data() + sp, tail);
    for (uint32_t i = 0; i < member_count; ++i)
        if (member_used[i] != members[i].csize) return false;
    return true;
}

static bool decompress_ziprecomp_mid(const uint8_t *in, size_t in_len, uint8_t *out, uint32_t raw_len, int threads) {
    if (in_len < 3 || (in[0] != 2 && in[0] != 4 && in[0] != 5 && in[0] != 6 && in[0] != 7)) return false;
    const uint8_t nctr_version = in[0];
    const uint8_t *p = in + 1;
    const uint8_t *end = in + in_len;
    uint32_t mask = 0;
    if (!read_uleb128_u32(p, end, mask) || mask >= (1u << NCTR_STREAM_COUNT)) return false;

    std::array<uint32_t, NCTR_STREAM_COUNT> rawlens{};
    std::array<uint32_t, NCTR_STREAM_COUNT> complens{};
    std::array<uint8_t, NCTR_STREAM_COUNT> codecs{};
    for (unsigned i = 0; i < NCTR_STREAM_COUNT; ++i) {
        if (!(mask & (1u << i))) continue;
        if (!read_uleb128_u32(p, end, rawlens[i]) || !read_uleb128_u32(p, end, complens[i]) || p >= end) return false;
        codecs[i] = *p++;
        if (codecs[i] > NCTR_CODEC_ABIT3) return false;
    }
    std::array<const uint8_t *, NCTR_STREAM_COUNT> compptr{};
    for (unsigned i = 0; i < NCTR_STREAM_COUNT; ++i) {
        if (!(mask & (1u << i))) continue;
        if (complens[i] > (size_t)(end - p)) return false;
        compptr[i] = p;
        p += complens[i];
    }
    if (p != end) return false;

    std::array<std::vector<uint8_t>, NCTR_STREAM_COUNT> ss;
    std::atomic<uint32_t> next_stream{0};
    std::atomic<bool> streams_good{true};
    auto stream_worker = [&]() {
        for (;;) {
            const uint32_t i = next_stream.fetch_add(1);
            if (i >= NCTR_STREAM_COUNT) break;
            if (!(mask & (1u << i))) continue;
            if (!nctr_decompress_one_stream(compptr[i], complens[i], codecs[i], ss[i], rawlens[i])) {
                streams_good.store(false);
                return;
            }
        }
    };
    const int nw = std::max(1, std::min<int>(threads, (int)NCTR_STREAM_COUNT));
    if (nw <= 1) {
        stream_worker();
    } else {
        std::vector<std::thread> pool;
        pool.reserve(nw);
        for (int i = 0; i < nw; ++i) pool.emplace_back(stream_worker);
        for (std::thread &th : pool) th.join();
    }
    if (!streams_good.load()) return false;
    if (nctr_version == 5 || nctr_version == 7)
        return decompress_universal_nctr_streams(ss, out, raw_len, nctr_version == 7);

    const std::vector<uint8_t> &skel = ss[NCTR_SKELETON];
    const std::vector<uint8_t> &ctrl = ss[NCTR_CTRL];
    const std::vector<uint8_t> &litrun = ss[NCTR_LITRUN];
    const std::vector<uint8_t> &lits = ss[NCTR_LIT];
    const std::vector<uint8_t> &lensym = ss[NCTR_LENSYM];
    const std::vector<uint8_t> &distsym = ss[NCTR_DISTSYM];
    const std::vector<uint8_t> &clsym = ss[NCTR_CLSYM];
    const std::vector<uint8_t> &stored = ss[NCTR_STORED];

    const uint8_t *cp = ctrl.data();
    const uint8_t *ce = cp + ctrl.size();
    const uint8_t *lp = litrun.data();
    const uint8_t *le = lp + litrun.size();
    uint32_t entry_count = 0;
    if (!read_uleb128_u32(cp, ce, entry_count) || !entry_count || entry_count > 100000 || cp >= ce) return false;
    const uint8_t central_mode = *cp++;
    if (central_mode > 1) return false;

    struct NctrLocalMeta {
        std::vector<uint8_t> name;
        std::array<uint8_t, 24> fixed{};
        uint32_t lho = 0;
    };
    std::vector<NctrLocalMeta> locals(entry_count);

    size_t litpos = 0, lensympos = 0, distsympos = 0, distxpos = 0, clsympos = 0, storedpos = 0;
    NctrUnpackBits lenxb, distxb, clxb;
    lenxb.reset(ss[NCTR_LENX]);
    distxb.reset(ss[NCTR_DISTX]);
    clxb.reset(ss[NCTR_CLX]);

    size_t sp = 0, op = 0;
    struct NctrReencodeTask {
        uint32_t outpos = 0;
        uint32_t csize = 0;
        nctrdef::ParsedDeflate pd;
        bool predictive = false;
        std::vector<uint8_t> predictive_payload;
    };
    std::vector<NctrReencodeTask> reencode_tasks;
    reencode_tasks.reserve(entry_count);
    for (uint32_t ei = 0; ei < entry_count; ++ei) {
        if (cp >= ce) return false;
        const uint8_t mode = *cp++;
        if (mode > (nctr_version == 6 ? 2 : 1)) return false;
        if (sp + 30 > skel.size() || zip_le32(skel.data() + sp) != 0x04034b50u) return false;
        const uint32_t method = zip_le16(skel.data() + sp + 8);
        const uint32_t csize = zip_le32(skel.data() + sp + 18);
        const uint32_t usize = zip_le32(skel.data() + sp + 22);
        const uint32_t nl = zip_le16(skel.data() + sp + 26);
        const uint32_t xl = zip_le16(skel.data() + sp + 28);
        const uint32_t hlen = 30u + nl + xl;
        if ((method != 0 && method != 8) || hlen > skel.size() - sp || hlen > raw_len - op) return false;
        NctrLocalMeta &lm = locals[ei];
        lm.lho = op;
        // Local fixed bytes 4..27 contain every central-duplicated field and
        // both length fields.  They are copied here so the central record can
        // be reconstructed without storing those bytes twice.
        std::memcpy(lm.fixed.data(), skel.data() + sp + 4, 24);
        lm.name.assign(skel.data() + sp + 30, skel.data() + sp + 30 + nl);
        std::memcpy(out + op, skel.data() + sp, hlen);
        sp += hlen;
        op += hlen;

        if (!mode) {
            if (csize > skel.size() - sp || csize > raw_len - op) return false;
            std::memcpy(out + op, skel.data() + sp, csize);
            sp += csize;
            op += csize;
            continue;
        }
        if (method != 8 || csize > raw_len - op) return false;

        if (mode == 2) {
            if (cp >= ce) return false;
            const uint8_t predictive_preset = *cp++;
            if (usize > NCTR_PREDICTIVE_MAX_OUTPUT || usize > stored.size() - storedpos) return false;
            NctrReencodeTask task;
            task.outpos = (uint32_t)op;
            task.csize = csize;
            task.predictive = true;
            const uint8_t *predictive_bytes = usize ? stored.data() + storedpos : nullptr;
            if (!nctr_predictive_encode_bytes(predictive_bytes, usize, predictive_preset,
                                              task.predictive_payload)) return false;
            storedpos += usize;
            if (task.predictive_payload.size() != csize) return false;
            reencode_tasks.push_back(std::move(task));
            op += csize;
            continue;
        }

        uint32_t nblocks = 0;
        if (!read_uleb128_u32(cp, ce, nblocks) || !nblocks || nblocks > 100000) return false;
        if ((size_t)(ce - cp) < 2) return false;
        nctrdef::ParsedDeflate pd;
        pd.trailing_pad_count = *cp++;
        pd.trailing_pad_bits = *cp++;
        if (pd.trailing_pad_count > 7) return false;
        pd.compressed_size = csize;
        uint64_t member_output = 0;

        for (uint32_t bi = 0; bi < nblocks; ++bi) {
            if (cp >= ce) return false;
            nctrdef::NctrDeflateBlock blk;
            blk.final = bi + 1 == nblocks;
            blk.type = *cp++;
            if (blk.type > 2) return false;
            if (blk.type == 0) {
                uint32_t slen = 0;
                if (!read_uleb128_u32(cp, ce, slen) || slen > 65535 || (size_t)(ce - cp) < 2) return false;
                blk.stored_len = (uint16_t)slen;
                blk.stored_pad_count = *cp++;
                blk.stored_pad_bits = *cp++;
                if (blk.stored_pad_count > 7 || slen > stored.size() - storedpos) return false;
                blk.stored_payload.assign(stored.begin() + storedpos, stored.begin() + storedpos + slen);
                storedpos += slen;
                member_output += slen;
                pd.blocks.push_back(std::move(blk));
                continue;
            }

            uint32_t nmatch = 0;
            if (!read_uleb128_u32(cp, ce, nmatch) || nmatch > 16u * 1024 * 1024) return false;
            if (blk.type == 2) {
                if ((size_t)(ce - cp) < 3) return false;
                blk.hlit = (uint16_t)(*cp++ + 257);
                blk.hdist = (uint8_t)(*cp++ + 1);
                blk.hclen = (uint8_t)(*cp++ + 4);
                if (blk.hlit > nctrdef::NCTR_MAX_LITLEN_SYMBOLS || blk.hdist > nctrdef::NCTR_MAX_DIST_SYMBOLS ||
                    blk.hclen > nctrdef::NCTR_CL_SYMBOLS || (size_t)(ce - cp) < blk.hclen) return false;
                blk.cl_code_lengths.fill(0);
                for (unsigned ii = 0; ii < blk.hclen; ++ii) {
                    const uint8_t x = *cp++;
                    if (x > 7) return false;
                    blk.cl_code_lengths[nctrdef::detail::CL_ORDER[ii]] = x;
                }
                uint32_t ncl = 0;
                if (!read_uleb128_u32(cp, ce, ncl) || ncl > 4096) return false;
                blk.cl_tokens.reserve(ncl);
                for (uint32_t ci = 0; ci < ncl; ++ci) {
                    if (clsympos >= clsym.size()) return false;
                    nctrdef::NctrCodeLengthToken ct;
                    ct.sym = clsym[clsympos++];
                    if (ct.sym > 18) return false;
                    uint32_t x = 0;
                    if (!clxb.read(nctrdef::detail::cl_extra_bits(ct.sym), x) || x > 127) return false;
                    ct.extra = (uint8_t)x;
                    blk.cl_tokens.push_back(ct);
                }
                std::vector<uint8_t> all_lens;
                const unsigned total = (unsigned)blk.hlit + blk.hdist;
                if (!nctr_rebuild_code_lengths(blk.cl_tokens, total, all_lens)) return false;
                blk.litlen_lengths.fill(0);
                blk.dist_lengths.fill(0);
                for (unsigned ii = 0; ii < blk.hlit; ++ii) blk.litlen_lengths[ii] = all_lens[ii];
                for (unsigned ii = 0; ii < blk.hdist; ++ii) blk.dist_lengths[ii] = all_lens[(size_t)blk.hlit + ii];
                if (!blk.litlen_lengths[256]) return false;
            }

            blk.tokens.reserve((size_t)nmatch * 2 + 8);
            for (uint32_t mi = 0; mi < nmatch; ++mi) {
                uint32_t run = 0;
                if (!read_uleb128_u32(lp, le, run) || run > lits.size() - litpos) return false;
                for (uint32_t r = 0; r < run; ++r) {
                    nctrdef::NctrDeflateToken lt;
                    lt.kind = 0;
                    lt.literal = lits[litpos++];
                    blk.tokens.push_back(lt);
                }
                member_output += run;
                uint32_t lsym = 0, dsym = 0, lex = 0, dex = 0, mlen = 0, mdist = 0;
                if (nctr_version == 2) {
                    if (lensympos >= lensym.size() || distsympos >= distsym.size()) return false;
                    lsym = 257u + lensym[lensympos++];
                    dsym = distsym[distsympos++];
                    if (lsym > 285 || dsym >= 30) return false;
                    uint16_t lbase = 0, dbase = 0;
                    unsigned lebits = 0, debits = 0;
                    if (!nctrdef::detail::length_code_fields(lsym, lbase, lebits) ||
                        !nctrdef::detail::dist_code_fields(dsym, dbase, debits)) return false;
                    if (!lenxb.read(lebits, lex) || !distxb.read(debits, dex)) return false;
                    mlen = (uint32_t)lbase + lex;
                    mdist = (uint32_t)dbase + dex;
                } else {
                    if (lensympos >= lensym.size() || distsympos >= distsym.size() ||
                        distxpos >= ss[NCTR_DISTX].size()) return false;
                    lsym = 257u + lensym[lensympos++];
                    if (lsym > 285) return false;
                    uint16_t lbase = 0;
                    unsigned lebits = 0;
                    if (!nctrdef::detail::length_code_fields(lsym, lbase, lebits) ||
                        !lenxb.read(lebits, lex)) return false;
                    mlen = (uint32_t)lbase + lex;
                    mdist = (uint32_t)distsym[distsympos++] |
                            ((uint32_t)ss[NCTR_DISTX][distxpos++] << 8);
                    uint16_t canon_dist_extra = 0;
                    uint8_t canon_dist_sym = 0;
                    if (!nctr_dist_canonical(mdist, canon_dist_sym, canon_dist_extra)) return false;
                    dsym = canon_dist_sym;
                    dex = canon_dist_extra;
                }
                if (!mdist || mdist > member_output || mlen > 258 || mdist > 32768) return false;
                nctrdef::NctrDeflateToken mt;
                mt.kind = 1;
                mt.len_sym = (uint16_t)lsym;
                mt.len_extra = (uint8_t)lex;
                mt.dist_sym = (uint8_t)dsym;
                mt.dist_extra = (uint16_t)dex;
                mt.length = (uint16_t)mlen;
                mt.distance = (uint16_t)mdist;
                blk.tokens.push_back(mt);
                member_output += mlen;
            }
            uint32_t tailrun = 0;
            if (!read_uleb128_u32(lp, le, tailrun) || tailrun > lits.size() - litpos) return false;
            for (uint32_t r = 0; r < tailrun; ++r) {
                nctrdef::NctrDeflateToken lt;
                lt.kind = 0;
                lt.literal = lits[litpos++];
                blk.tokens.push_back(lt);
            }
            member_output += tailrun;
            pd.blocks.push_back(std::move(blk));
        }
        if (member_output != usize) return false;
        pd.uncompressed_size = member_output;
        NctrReencodeTask task;
        task.outpos = (uint32_t)op;
        task.csize = csize;
        task.pd = std::move(pd);
        reencode_tasks.push_back(std::move(task));
        op += csize;
    }

    const bool extra_streams_finished = nctr_version == 2
        ? (lenxb.finished() && distxb.finished())
        : (distxpos == ss[NCTR_DISTX].size() && lenxb.finished());
    if (cp != ce || lp != le || litpos != lits.size() || lensympos != lensym.size() ||
        distsympos != distsym.size() || clsympos != clsym.size() || storedpos != stored.size() ||
        !extra_streams_finished || !clxb.finished()) return false;

    // Re-encoding independent ZIP members is embarrassingly parallel once the
    // sequential control streams have been replayed.  Keep the same deterministic
    // output bytes while shortening the multicore critical path.
    auto run_reencode_tasks = [&]() -> bool {
        std::atomic<uint32_t> next_task{0};
        std::atomic<bool> good{true};
        auto worker = [&]() {
            std::vector<uint8_t> zout;
            for (;;) {
                const uint32_t i = next_task.fetch_add(1);
                if (i >= reencode_tasks.size()) break;
                const NctrReencodeTask &t = reencode_tasks[i];
                if (t.predictive) {
                    if (t.predictive_payload.size() != t.csize) {
                        good.store(false);
                        return;
                    }
                    std::memcpy(out + t.outpos, t.predictive_payload.data(), t.csize);
                    continue;
                }
                if (!nctrdef::reencode_deflate(t.pd, zout) || zout.size() != t.csize) {
                    good.store(false);
                    return;
                }
                std::memcpy(out + t.outpos, zout.data(), t.csize);
            }
        };
        const int nw = std::max(1, std::min<int>(threads, (int)std::min<size_t>(reencode_tasks.size(), 64)));
        if (nw <= 1 || reencode_tasks.size() < 8) {
            worker();
        } else {
            std::vector<std::thread> pool;
            pool.reserve(nw);
            for (int i = 0; i < nw; ++i) pool.emplace_back(worker);
            for (std::thread &th : pool) th.join();
        }
        return good.load();
    };
    if (!central_mode) {
        if (skel.size() - sp > raw_len - op) return false;
        std::memcpy(out + op, skel.data() + sp, skel.size() - sp);
        op += skel.size() - sp;
        return op == raw_len && run_reencode_tasks();
    }

    // Rebuild central-directory records.  The serialized form contains only
    // central-specific attributes, lengths, extra/comment payloads, and tail;
    // every duplicated fixed field and every filename comes from the local
    // headers that have already been reconstructed byte-for-byte.
    for (uint32_t ei = 0; ei < entry_count; ++ei) {
        if (sp + 8 > skel.size() || op + 46 > raw_len) return false;
        const NctrLocalMeta &lm = locals[ei];
        uint8_t hdr[46] = {};
        hdr[0] = 'P'; hdr[1] = 'K'; hdr[2] = 1; hdr[3] = 2;
        hdr[4] = skel[sp];
        hdr[5] = skel[sp + 1];
        hdr[34] = skel[sp + 2];
        hdr[35] = skel[sp + 3];
        hdr[36] = skel[sp + 4];
        hdr[37] = skel[sp + 5];
        hdr[38] = skel[sp + 6];
        hdr[39] = skel[sp + 7];
        hdr[40] = skel[sp + 8];
        hdr[41] = skel[sp + 9];
        sp += 10;
        // lm.fixed holds local bytes 4..27.  Central version-needed starts at
        // byte 6 and otherwise uses the same contiguous fields in a different
        // arrangement, so copy field-by-field.
        hdr[6] = lm.fixed[0]; hdr[7] = lm.fixed[1];
        hdr[8] = lm.fixed[2]; hdr[9] = lm.fixed[3];
        hdr[10] = lm.fixed[4]; hdr[11] = lm.fixed[5];
        hdr[12] = lm.fixed[6]; hdr[13] = lm.fixed[7];
        hdr[14] = lm.fixed[8]; hdr[15] = lm.fixed[9];
        for (unsigned k = 0; k < 12; ++k) hdr[16 + k] = lm.fixed[10 + k];
        const uint32_t nl = zip_le16(lm.fixed.data() + 22);
        const uint8_t *xp = skel.data() + sp;
        const uint8_t *xe = skel.data() + skel.size();
        uint32_t xcen = 0, ccen = 0;
        if (!read_uleb128_u32(xp, xe, xcen) || !read_uleb128_u32(xp, xe, ccen)) return false;
        sp = (size_t)(xp - skel.data());
        if (nl > 65535 || xcen > 65535 || ccen > 65535) return false;
        hdr[28] = (uint8_t)nl;
        hdr[29] = (uint8_t)(nl >> 8);
        hdr[30] = (uint8_t)xcen;
        hdr[31] = (uint8_t)(xcen >> 8);
        hdr[32] = (uint8_t)ccen;
        hdr[33] = (uint8_t)(ccen >> 8);
        hdr[42] = (uint8_t)lm.lho;
        hdr[43] = (uint8_t)(lm.lho >> 8);
        hdr[44] = (uint8_t)(lm.lho >> 16);
        hdr[45] = (uint8_t)(lm.lho >> 24);
        if (nl != lm.name.size() || xcen + ccen > skel.size() - sp ||
            46u + nl + xcen + ccen > raw_len - op) return false;
        std::memcpy(out + op, hdr, 46);
        op += 46;
        std::memcpy(out + op, lm.name.data(), nl);
        op += nl;
        std::memcpy(out + op, skel.data() + sp, xcen + ccen);
        op += xcen + ccen;
        sp += xcen + ccen;
    }
    if (skel.size() - sp > raw_len - op) return false;
    std::memcpy(out + op, skel.data() + sp, skel.size() - sp);
    op += skel.size() - sp;
    return op == raw_len && run_reencode_tasks();
}

static std::vector<uint8_t> compress_hybrid_ziprecomp_block(const uint8_t *in, uint32_t len,
                                                             uint32_t zstart, uint32_t zend) {
    std::vector<uint8_t> pre, mid, post;
    if (zstart) pre = compress_ppm_block(in, zstart);
    if (zend > zstart) mid = compress_ziprecomp_mid(in + zstart, zend - zstart);
    if (mid.empty()) return {};
    if (zend < len) post = compress_ppm_block(in + zend, len - zend);
    std::vector<uint8_t> out;
    out.reserve(16 + pre.size() + mid.size() + post.size());
    out.push_back(0);
    write_uleb128_u32(out, zstart);
    write_uleb128_u32(out, zend);
    write_uleb128_u32(out, (uint32_t)pre.size());
    write_uleb128_u32(out, (uint32_t)mid.size());
    out.insert(out.end(), pre.begin(), pre.end());
    out.insert(out.end(), mid.begin(), mid.end());
    out.insert(out.end(), post.begin(), post.end());
    return out;
}

static bool decompress_hybrid_ziprecomp_block(const uint8_t *in, size_t in_len, uint8_t *out, uint32_t raw_len, int threads) {
    if (in_len < 2 || in[0] != 0) return false;
    const uint8_t *p = in + 1;
    const uint8_t *end = in + in_len;
    uint32_t zstart, zend, pre_len, mid_len;
    if (!read_uleb128_u32(p, end, zstart) || !read_uleb128_u32(p, end, zend) ||
        !read_uleb128_u32(p, end, pre_len) || !read_uleb128_u32(p, end, mid_len)) return false;
    if (zstart > raw_len || zend < zstart || zend > raw_len) return false;
    const uint64_t head_len = (uint64_t)pre_len + mid_len;
    if (head_len > (uint64_t)(end - p)) return false;
    const uint8_t *pre = p;
    const uint8_t *mid = pre + pre_len;
    const uint8_t *post = mid + mid_len;
    const size_t post_len = (size_t)(end - post);
    const uint32_t mid_raw = zend - zstart;
    const uint32_t post_raw = raw_len - zend;
    if ((zstart == 0) != (pre_len == 0) || (mid_raw == 0) != (mid_len == 0) ||
        (post_raw == 0) != (post_len == 0)) return false;

    bool pre_ok = true, mid_ok = true, post_ok = true;
    auto run_pre = [&]() { if (zstart) pre_ok = decompress_ppm_block(pre, pre_len, out, zstart); };
    auto run_mid = [&]() { if (mid_raw) mid_ok = decompress_ziprecomp_mid(mid, mid_len, out + zstart, mid_raw, std::max(1, threads - 2)); };
    auto run_post = [&]() { if (post_raw) post_ok = decompress_ppm_block(post, post_len, out + zend, post_raw); };
    if (threads > 1 && ((zstart != 0) + (mid_raw != 0) + (post_raw != 0) > 1)) {
        std::thread tpre(run_pre), tmid(run_mid), tpost(run_post);
        tpre.join(); tmid.join(); tpost.join();
    } else {
        run_pre(); run_mid(); run_post();
    }
    return pre_ok && mid_ok && post_ok;
}

static std::vector<uint8_t> compress_hybrid_zip_block(const uint8_t *in, uint32_t len,
                                                       uint32_t zstart, uint32_t zend) {
    std::vector<uint8_t> pre, mid, post;
    if (zstart) pre = compress_ppm_block(in, zstart);
    if (zend > zstart) mid = compress_lz_block(in + zstart, zend - zstart);
    if (zend < len) post = compress_ppm_block(in + zend, len - zend);

    std::vector<uint8_t> out;
    out.reserve(16 + pre.size() + mid.size() + post.size());
    out.push_back(0);
    write_uleb128_u32(out, zstart);
    write_uleb128_u32(out, zend);
    write_uleb128_u32(out, (uint32_t)pre.size());
    write_uleb128_u32(out, (uint32_t)mid.size());
    out.insert(out.end(), pre.begin(), pre.end());
    out.insert(out.end(), mid.begin(), mid.end());
    out.insert(out.end(), post.begin(), post.end());
    return out;
}

static bool decompress_hybrid_zip_block(const uint8_t *in, size_t in_len, uint8_t *out, uint32_t raw_len) {
    if (in_len < 2 || in[0] != 0) return false;
    const uint8_t *p = in + 1;
    const uint8_t *end = in + in_len;
    uint32_t zstart, zend, pre_len, mid_len;
    if (!read_uleb128_u32(p, end, zstart) || !read_uleb128_u32(p, end, zend) ||
        !read_uleb128_u32(p, end, pre_len) || !read_uleb128_u32(p, end, mid_len)) return false;
    if (zstart > raw_len || zend < zstart || zend > raw_len) return false;
    const uint64_t head_len = (uint64_t)pre_len + mid_len;
    if (head_len > (uint64_t)(end - p)) return false;
    const uint8_t *pre = p;
    const uint8_t *mid = pre + pre_len;
    const uint8_t *post = mid + mid_len;
    const size_t post_len = (size_t)(end - post);

    if (zstart) {
        if (!decompress_ppm_block(pre, pre_len, out, zstart)) return false;
    } else if (pre_len) return false;
    const uint32_t mid_raw = zend - zstart;
    if (mid_raw) {
        if (!decompress_lz_block(mid, mid_len, out + zstart, mid_raw)) return false;
    } else if (mid_len) return false;
    const uint32_t post_raw = raw_len - zend;
    if (post_raw) {
        if (!decompress_ppm_block(post, post_len, out + zend, post_raw)) return false;
    } else if (post_len) return false;
    return true;
}

static inline void analyze_block_sample(const uint8_t *in, uint32_t len,
                                       double &entropy, double &nul_frac,
                                       double &ctrl_frac, double &branch_frac) noexcept {
    const uint32_t n = std::min<uint32_t>(len, 65536);
    if (!n) {
        entropy = nul_frac = ctrl_frac = branch_frac = 0;
        return;
    }
    uint32_t hist[256] = {};
    uint32_t nul = 0, ctrl = 0, branch = 0;
    for (uint32_t i = 0; i < n; ++i) {
        const uint8_t b = in[i];
        ++hist[b];
        nul += b == 0;
        ctrl += (b < 32 && b != 9 && b != 10 && b != 13) || b == 127;
        branch += b == 0xe8 || b == 0xe9;
    }
    double h = 0;
    for (unsigned i = 0; i < 256; ++i) {
        if (!hist[i]) continue;
        const double p = (double)hist[i] / n;
        h -= p * (std::log(p) / std::log(2.0));
    }
    entropy = h;
    nul_frac = (double)nul / n;
    ctrl_frac = (double)ctrl / n;
    branch_frac = (double)branch / n;
}

// Large general-purpose streams use the self-contained parallel BWT+QLFC
// engine.  The outer fast archive supplies the exact block length; the inner
// PBWT payload is additionally magic/version/length/CRC self-describing.
static constexpr uint64_t FAST_BWT_MIN_INPUT_SIZE = 4ull << 20;
static inline uint64_t fast_bwt_block_size_cfg() {
    static const uint64_t v = []() -> uint64_t {
        const char *e = std::getenv("PIPR_BWT_BLOCK_MB");
        if (e && *e) return std::clamp<uint64_t>((uint64_t)std::atoll(e) << 20, 1ull << 20, 2000ull << 20);
        // Moderate outer blocks expose independent work to the fast archive
        // scheduler while retaining enough cross-block history for text and
        // executable payloads.  Browser blocks still pass an explicit 2 MiB
        // size and are unaffected by this default.
        return 32ull << 20;
    }();
    return v;
}
#define FAST_BWT_BLOCK_SIZE (fast_bwt_block_size_cfg())

static std::vector<uint8_t> compress_bwt_block(const uint8_t *in, uint32_t len, int threads) {
    pipr_bwt::Options opt;
    opt.threads = std::max(1, threads);
    opt.use_lzp = true;
    opt.lzp_min_len = 64;
    opt.allow_store_fallback = true;
    static const size_t seg_kb = [] {
        const char *e = std::getenv("PIPR_BWT_SEG_KB");
        return (e && *e) ? (size_t)std::atoll(e) : (size_t)0;
    }();
    // Blocks of 128 MiB and more code 8 MiB entropy segments instead of
    // 1 MiB (fewer QLFC model resets; >= 32 segments still feed 8 threads).
    // Smaller blocks keep 1 MiB, so their bytes are unchanged.
    if (seg_kb != 0) opt.entropy_segment = seg_kb << 10;
    else if (len >= (128u << 20)) opt.entropy_segment = size_t{8} << 20;
    std::vector<uint8_t> out;
    if (!pipr_bwt::compress(in, len, out, opt)) return {};
    return out;
}

static bool decompress_bwt_block(const uint8_t *in, size_t in_len, uint8_t *out, uint32_t raw_len, int threads) {
    if (in_len < pipr_bwt_detail::kFixedHeaderSize + pipr_bwt_detail::kTrailerSize) return false;
    // Validate the inner self-describing length against the outer block table
    // before invoking the BWT decoder or allocating its output vector.  This
    // keeps forged inner lengths subordinate to the archive's expansion caps.
    if (zip_le32(in) != pipr_bwt_detail::kMagic || in[4] != pipr_bwt_detail::kVersion ||
        zip_le64(in + 8) != raw_len || raw_len > pipr_bwt::kAbsoluteMaxOutputSize) return false;
    std::string err;
    return pipr_bwt::decompress_into(in, in_len, out, raw_len, std::max(1, threads), &err, raw_len);
}

static EncodedBlock compress_block(const uint8_t *in, uint32_t len, bool large_stream_context = false, int bwt_threads = 1, bool low_memory = false, bool force_store = false) {
    if (force_store) return EncodedBlock{METHOD_STORE, std::vector<uint8_t>(in, in + len)};
    const size_t rle_size = rle_encoded_size(in, len);
    double entropy = 0, nul_frac = 0, ctrl_frac = 0, branch_frac = 0;
    analyze_block_sample(in, len, entropy, nul_frac, ctrl_frac, branch_frac);
    if (low_memory) {
        std::vector<uint8_t> lz = low_memory_lz_worth_scanning(in, len)
            ? compress_lz_block_chain(in, len, 16)
            : std::vector<uint8_t>();
        const bool lz_valid = !lz.empty() && lz.size() < (size_t)len && entropy_block_geometry_valid(len, (uint32_t)lz.size());
        const bool rle_valid = rle_size < (size_t)len;
        if (rle_valid && (!lz_valid || rle_size <= lz.size())) {
            return EncodedBlock{METHOD_RLE, rle_encode(in, len)};
        }
        if (lz_valid) {
            return EncodedBlock{METHOD_LZ, std::move(lz)};
        }
        return EncodedBlock{METHOD_STORE, std::vector<uint8_t>(in, in + len)};
    }
    uint32_t zstart = 0, zend = 0;
    bool has_zip = len >= 65536 && find_zip_extent(in, len, zstart, zend);
    if (!has_zip && len >= 32) {
        static constexpr uint8_t pngsig[8] = {137, 80, 78, 71, 13, 10, 26, 10};
        const bool gzip_magic = in[0] == 0x1f && in[1] == 0x8b && in[2] == 8;
        const bool png_magic = std::memcmp(in, pngsig, 8) == 0;
        const bool zlib_magic = ((unsigned)in[0] * 256u + in[1]) % 31u == 0 && (in[0] & 15u) == 8u;
        const bool zip_magic = zip_le32(in) == 0x04034b50u;
        if (gzip_magic || png_magic || zlib_magic || zip_magic) {
            zstart = 0;
            zend = len;
            has_zip = true;
        }
    }
    const bool text_like = nul_frac == 0.0 && ctrl_frac < 0.02 && entropy < 7.2;
    const bool random_like = entropy > 7.85 && nul_frac < 0.02;

    size_t best_size = len;
    uint8_t best_method = METHOD_STORE;
    std::vector<uint8_t> ppm, rle, lz, hybrid, zrecomp, eppm, elz, u16r, columnar, qrecord, raster2d, varrec, bwt;

    const U16DetectResult u16det = detect_u16_raster(in, len);

    if (rle_size < best_size) {
        rle = rle_encode(in, len);
        if (rle.size() < best_size) {
            best_size = rle.size();
            best_method = METHOD_RLE;
        }
    }

    // A strict ZIP parse is a strong container signal.  In the common compressed-
    // container case the tri-modal hybrid dominates plain PPM by a wide margin,
    // so use the fast path and avoid two whole-block PPM passes whose result is
    // already predictable.  Exact LZ output is still measured as a fallback.
    double zentropy = 0, znul = 0, zctrl = 0, zbranch = 0;
    if (has_zip && zend > zstart) {
        analyze_block_sample(in + zstart, zend - zstart, zentropy, znul, zctrl, zbranch);
    }
    const bool fast_container = has_zip && (uint64_t)(zend - zstart) * 3 >= (uint64_t)len && zentropy > 7.3;
    bool varrec_lock = false;
    if (len >= 12288 && !u16det.ok && !fast_container && !random_like && !text_like) {
        varrec = compress_varrec_block(in, len);
        varrec_lock = !varrec.empty() && varrec.size() * 4 < len;
        if (varrec_lock) {
            best_size = varrec.size();
            best_method = METHOD_VARREC;
        }
    }

    bool qrecord_lock = false;
    double qrecord_h1_ratio = 0.0;
    if (!varrec_lock && len >= 8192 && !u16det.ok && !fast_container && !random_like && !text_like) {
        const pipr_fusion::qrecord::Detected qdet = pipr_fusion::qrecord::detect_phase(in, len);
        if (qdet.stride) {
            qrecord = compress_qrecord_block(in, len, qdet, &qrecord_h1_ratio);
            qrecord_lock = !qrecord.empty() && qrecord.size() * 2 < len;
            if (qrecord_lock) {
                best_size = qrecord.size();
                best_method = METHOD_QRECORD;
            }
        }
    }
    // Dense high-order-entropy qrecord planes are the smooth-physics regime
    // in which byte-plane LZ scanning is both slow and statistically redundant
    // with the numeric transform.  The low-entropy cases still run the full
    // columnar candidate because plane-oriented LZ can dominate there.
    const bool qrecord_dominant_lock = qrecord_lock && qrecord.size() * 32 < (size_t)len;
    const bool qrecord_smooth_lock = qrecord_dominant_lock ||
                                     (qrecord_lock && qrecord_h1_ratio > 0.70 &&
                                      qrecord.size() * 5 < (size_t)len * 3);
    bool columnar_lock = false;
    if (!varrec_lock && !qrecord_smooth_lock && len >= 8192 && !u16det.ok && !fast_container && !random_like && !text_like) {
        const ColumnarDetect coldet = detect_columnar_records(in, len);
        if (coldet.stride) {
            columnar = compress_columnar_block(in, len, coldet);
            columnar_lock = !columnar.empty() && columnar.size() * 2 < len;
            if (columnar_lock && columnar.size() < best_size) {
                best_size = columnar.size();
                best_method = METHOD_COLUMNAR;
            }
        }
    }
    const bool need_ppm = !large_stream_context && !u16det.ok && !fast_container && !random_like && !columnar_lock && !qrecord_lock && !varrec_lock;
    if (need_ppm) {
        ppm = compress_ppm_block(in, len);
        if (ppm.size() < best_size) {
            best_size = ppm.size();
            best_method = METHOD_PPM;
        }
    }

    if (has_zip) {
        zrecomp = compress_hybrid_ziprecomp_block(in, len, zstart, zend);
        if (!zrecomp.empty() && zrecomp.size() < best_size) {
            best_size = zrecomp.size();
            best_method = METHOD_ZIPRECOMP;
        }
    }
    if (!columnar.empty() && !columnar_lock && columnar.size() < best_size) {
        best_size = columnar.size();
        best_method = METHOD_COLUMNAR;
    }

    if (!qrecord.empty() && !qrecord_lock && qrecord.size() < best_size) {
        best_size = qrecord.size();
        best_method = METHOD_QRECORD;
    }

    if (!varrec.empty() && !varrec_lock && varrec.size() < best_size) {
        best_size = varrec.size();
        best_method = METHOD_VARREC;
    }

    const bool ziprecomp_active = best_method == METHOD_ZIPRECOMP;

    const bool try_lz = !ziprecomp_active && !qrecord_lock && !varrec_lock && !random_like && (fast_container || entropy > 7.5 || branch_frac > 0.005);
    if (len >= 4096 && try_lz) {
        lz = compress_lz_block(in, len);
        if (!lz.empty() && lz.size() < best_size) {
            best_size = lz.size();
            best_method = METHOD_LZ;
        }
    }

    if (has_zip && !ziprecomp_active) {
        hybrid = compress_hybrid_zip_block(in, len, zstart, zend);
        if (!hybrid.empty() && hybrid.size() < best_size) {
            best_size = hybrid.size();
            best_method = METHOD_HYBRID;
        }
    }

    bool raster2d_lock = false;
    if (len >= 24576 && !fast_container && !random_like && !text_like && !qrecord_lock && !columnar_lock && !varrec_lock) {
        // The legacy u16 detector is a cheap strong wake-up for 16-bit medical
        // rasters.  For other binary inputs the full geometry scan is still
        // general, but structured record locks above suppress the expensive
        // scan on database/table streams where a byte lattice is meaningless.
        const uint32_t width_hint = u16det.ok && u16det.width > 0 ? (uint32_t)u16det.width : 0;
        raster2d = compress_raster2d_block(in, len, width_hint);
        if (!raster2d.empty() && raster2d.size() < best_size) {
            best_size = raster2d.size();
            best_method = METHOD_RASTER2D;
            // A sub-45% raster payload is a high-confidence causal-image regime.
            // In that regime the older split low/high-byte residual lane is
            // statistically redundant, so retain exact competition only for
            // marginal detections and keep the fast-tier encode fast.
            raster2d_lock = raster2d.size() * 20 < (size_t)len * 9;
        }
    }

    if (u16det.ok && !raster2d_lock) {
        u16r = compress_u16raster_block(in, len, u16det);
        if (!u16r.empty() && u16r.size() < best_size) {
            best_size = u16r.size();
            best_method = METHOD_U16RASTER;
        }
    }

    // E8E9+PPMd is expensive, so gate it to inputs with a plausibly dense x86
    // branch stream.  It remains exact-size-selected whenever tried; mozilla's
    // sparse/container mixture intentionally does not pay this cost.
    if (len >= 4096 && need_ppm && !text_like && branch_frac > 0.012) {
        std::vector<uint8_t> x(in, in + len);
        e8e9_transform_in_place(x.data(), len, false);
        eppm = compress_ppm_block(x.data(), len);
        if (eppm.size() < best_size) {
            best_size = eppm.size();
            best_method = METHOD_PPM_E8E9;
        }
        elz = compress_lz_block(x.data(), len);
        if (!elz.empty() && elz.size() < best_size) {
            best_size = elz.size();
            best_method = METHOD_LZ_E8E9;
        }
    }

    // BWT is the large-stream general lane.  It is exact-size-competed after
    // all specialized detectors, but obvious run/store and runaway structured
    // wins are not made to pay for a predictable extra whole-block transform.
    const bool specialized_dominant = best_method != METHOD_STORE && best_size * 8 < (size_t)len;
    if (large_stream_context && !random_like && !specialized_dominant) {
        bwt = compress_bwt_block(in, len, bwt_threads);
        if (!bwt.empty() && bwt.size() < best_size) {
            best_size = bwt.size();
            best_method = METHOD_BWT;
        }
    }

    if (best_method != METHOD_STORE && !compressed_block_geometry_valid(len, best_size)) {
        // A specialized lane can be too effective for the decoder's anti-bomb
        // geometry on extreme input.  Prefer another candidate that was already
        // computed when it remains decodable; only fall back to store otherwise.
        size_t valid_size = len;
        uint8_t valid_method = METHOD_STORE;
        auto consider_valid = [&](uint8_t method, const std::vector<uint8_t> &candidate) {
            if (!candidate.empty() && candidate.size() < valid_size &&
                compressed_block_geometry_valid(len, candidate.size())) {
                valid_size = candidate.size();
                valid_method = method;
            }
        };
        consider_valid(METHOD_RLE, rle);
        consider_valid(METHOD_LZ, lz);
        consider_valid(METHOD_HYBRID, hybrid);
        consider_valid(METHOD_ZIPRECOMP, zrecomp);
        consider_valid(METHOD_PPM_E8E9, eppm);
        consider_valid(METHOD_LZ_E8E9, elz);
        consider_valid(METHOD_U16RASTER, u16r);
        consider_valid(METHOD_COLUMNAR, columnar);
        consider_valid(METHOD_QRECORD, qrecord);
        consider_valid(METHOD_RASTER2D, raster2d);
        consider_valid(METHOD_VARREC, varrec);
        consider_valid(METHOD_BWT, bwt);
        consider_valid(METHOD_PPM, ppm);
        best_size = valid_size;
        best_method = valid_method;
    }

    if (best_method == METHOD_STORE) return EncodedBlock{METHOD_STORE, std::vector<uint8_t>(in, in + len)};
    if (best_method == METHOD_RLE) return EncodedBlock{METHOD_RLE, std::move(rle)};
    if (best_method == METHOD_LZ) return EncodedBlock{METHOD_LZ, std::move(lz)};
    if (best_method == METHOD_HYBRID) return EncodedBlock{METHOD_HYBRID, std::move(hybrid)};
    if (best_method == METHOD_ZIPRECOMP) return EncodedBlock{METHOD_ZIPRECOMP, std::move(zrecomp)};
    if (best_method == METHOD_PPM_E8E9) return EncodedBlock{METHOD_PPM_E8E9, std::move(eppm)};
    if (best_method == METHOD_LZ_E8E9) return EncodedBlock{METHOD_LZ_E8E9, std::move(elz)};
    if (best_method == METHOD_U16RASTER) return EncodedBlock{METHOD_U16RASTER, std::move(u16r)};
    if (best_method == METHOD_COLUMNAR) return EncodedBlock{METHOD_COLUMNAR, std::move(columnar)};
    if (best_method == METHOD_QRECORD) return EncodedBlock{METHOD_QRECORD, std::move(qrecord)};
    if (best_method == METHOD_RASTER2D) return EncodedBlock{METHOD_RASTER2D, std::move(raster2d)};
    if (best_method == METHOD_VARREC) return EncodedBlock{METHOD_VARREC, std::move(varrec)};
    if (best_method == METHOD_BWT) return EncodedBlock{METHOD_BWT, std::move(bwt)};
    if (best_method == METHOD_PPM) return EncodedBlock{METHOD_PPM, std::move(ppm)};
    return EncodedBlock{METHOD_STORE, std::vector<uint8_t>(in, in + len)};
}
static bool decompress_ppm_block(const uint8_t *in, size_t in_len, uint8_t *out, uint32_t raw_len, unsigned ppm_order) {
    CPpmd8 pp;
    Ppmd8_Construct(&pp);
    if (!Ppmd8_Alloc(&pp, ppmd_memory_for(raw_len), &PPMD_STD_ALLOC)) return false;
    Ppmd8_Init(&pp, ppm_order, PPMD8_RESTORE_METHOD_RESTART);

    PpmdMemIn mi{{ppmd_mem_read}, (const Byte *)in, in_len, 0, 0, false};
    pp.Stream.In = &mi.vt;
    if (!Ppmd8_Init_RangeDec(&pp)) {
        Ppmd8_Free(&pp, &PPMD_STD_ALLOC);
        return false;
    }
    for (uint32_t i = 0; i < raw_len; ++i) {
        if (mi.eof_error) {
            Ppmd8_Free(&pp, &PPMD_STD_ALLOC);
            return false;
        }
        int sym = Ppmd8_DecodeSymbol(&pp);
        if (sym < 0) {
            Ppmd8_Free(&pp, &PPMD_STD_ALLOC);
            return false;
        }
        out[i] = (uint8_t)sym;
    }
    if (mi.eof_error || mi.pos != mi.len) {
        Ppmd8_Free(&pp, &PPMD_STD_ALLOC);
        return false;
    }

    Ppmd8_Free(&pp, &PPMD_STD_ALLOC);
    return true;
}

// ---------------------------------------------------------------------------
// File framing. Every block carries an explicit method byte; method selection
// is part of the compressed format rather than an implicit length special case.
//   magic(2="EZ") version(1) flags(1) raw_size(uvar) num_blocks(uvar)
//   per block: [raw_len(uvar) only when num_blocks>1] comp_len(uvar) method(1)
// ---------------------------------------------------------------------------
static inline void write_uleb128_u64(std::vector<uint8_t> &out, uint64_t v) {
    while (v >= 128) {
        out.push_back((uint8_t)((v & 0x7f) | 0x80));
        v >>= 7;
    }
    out.push_back((uint8_t)v);
}

static inline bool read_uleb128_u64(const uint8_t *&p, const uint8_t *end, uint64_t &v) noexcept {
    v = 0;
    unsigned shift = 0;
    for (unsigned i = 0;; ++i) {
        if (p >= end || i == 10) return false;
        const uint8_t x = *p++;
        if (i == 9 && x > 1) return false;
        v |= (uint64_t)(x & 0x7f) << shift;
        if (!(x & 0x80)) return true;
        shift += 7;
    }
}

[[maybe_unused]] static void write_u32(std::vector<uint8_t> &buf, uint32_t v) {
    for (int i = 0; i < 4; ++i) buf.push_back((uint8_t)(v >> (i * 8)));
}
[[maybe_unused]] static void write_u64(std::vector<uint8_t> &buf, uint64_t v) {
    for (int i = 0; i < 8; ++i) buf.push_back((uint8_t)(v >> (i * 8)));
}
[[maybe_unused]] static uint32_t read_u32(const uint8_t *p) {
    uint32_t v = 0;
    for (int i = 0; i < 4; ++i) v |= (uint32_t)p[i] << (i * 8);
    return v;
}
[[maybe_unused]] static uint64_t read_u64(const uint8_t *p) {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) v |= (uint64_t)p[i] << (i * 8);
    return v;
}

struct CompressResult {
    bool ok = false;
    std::string error;
    std::vector<uint8_t> archive;
    uint64_t raw_size = 0;
    uint64_t compressed_size = 0;
    uint32_t blocks = 0;
    int workers = 1;
    double total_seconds = 0.0;
};

inline CompressResult compress_buffer(const uint8_t *input_data, size_t input_size,
                                      int threads, uint64_t block_size = 0, bool low_memory = false, bool force_store = false) {
    CompressResult result;
    if (!input_data && input_size != 0) {
        result.error = "null input buffer";
        return result;
    }
    const uint64_t fsize = (uint64_t)input_size;
    result.raw_size = fsize;

    g_runtime_threads.store(threads);
    auto t0 = std::chrono::steady_clock::now();

    uint32_t nblocks = 1;
    uint32_t seed_len = 0;
    uint32_t data_blocks = 0;
    bool seeded_layout = false;
    bool large_deterministic_layout = false;
    if (fsize > 0 && block_size > 0) {
        nblocks = (uint32_t)((fsize + block_size - 1) / block_size);
    } else if (fsize >= FAST_BWT_MIN_INPUT_SIZE) {
        large_deterministic_layout = true;
        nblocks = fsize <= FAST_BWT_BLOCK_SIZE ? 1u : (uint32_t)((fsize + FAST_BWT_BLOCK_SIZE - 1) / FAST_BWT_BLOCK_SIZE);
    } else if (fsize > 0 && threads > 1) {
        uint64_t max_blk = std::max<uint64_t>(1, fsize / (1024 * 1024));
        data_blocks = (uint32_t)std::min<uint64_t>(threads, max_blk);
#ifndef PIPR_FAST_FANOUT_NUM
#define PIPR_FAST_FANOUT_NUM 3
#endif
#ifndef PIPR_FAST_FANOUT_DEN
#define PIPR_FAST_FANOUT_DEN 4
#endif
        // A shared seeded block is serial on both sides.  Using three quarters
        // of the worker count for payload blocks recovers most of the lost
        // parallelism while keeping the per-block contexts large enough that
        // the warm-model ratio gain dominates the extra serial seed cost.
        data_blocks = std::max<uint32_t>(1, (uint32_t)((data_blocks * (uint64_t)PIPR_FAST_FANOUT_NUM) / PIPR_FAST_FANOUT_DEN));
        double entropy = 0, nul_frac = 0, ctrl_frac = 0, branch_frac = 0;
        analyze_block_sample(input_data, (uint32_t)std::min<uint64_t>(fsize, 65536),
                             entropy, nul_frac, ctrl_frac, branch_frac);
        const bool text_like = nul_frac == 0.0 && ctrl_frac < 0.02 && entropy < 7.2;
        if (!force_store && text_like && data_blocks > 1 && fsize >= (8u << 20)) {
#ifndef PIPR_FAST_SEED_PCT
#define PIPR_FAST_SEED_PCT 5
#endif
            // A modest shared warm-up prefix recovers most of the cross-block
            // adaptation loss on large text corpora.  The fanout is limited to
            // three quarters of the workers: that slightly enlarges each payload
            // block and is required to stay inside the strict ns_corpus ratio
            // guardrail, at a measurable but bounded parallel-speed cost.
            seed_len = (uint32_t)((fsize * (uint64_t)PIPR_FAST_SEED_PCT) / 100u);
            if (seed_len >= 65536 && (fsize - seed_len) / data_blocks >= 262144) {
                seeded_layout = true;
                nblocks = data_blocks + 1;
            } else {
                seed_len = 0;
            }
        }
        if (!seeded_layout) nblocks = data_blocks;
    }

    struct BlockRange { uint64_t off; uint32_t len; };
    std::vector<BlockRange> ranges(nblocks);
    if (large_deterministic_layout) {
        uint64_t pos = 0;
        for (uint32_t i = 0; i < nblocks; ++i) {
            const uint64_t len64 = std::min<uint64_t>(FAST_BWT_BLOCK_SIZE, fsize - pos);
            ranges[i] = {pos, (uint32_t)len64};
            pos += len64;
        }
    } else if (seeded_layout) {
        ranges[0] = {0, seed_len};
        const uint64_t rem = fsize - seed_len;
        for (uint32_t i = 0; i < data_blocks; ++i) {
            uint64_t s = seed_len + (rem * i) / data_blocks;
            uint64_t e = seed_len + (rem * (i + 1)) / data_blocks;
            ranges[i + 1] = {s, (uint32_t)(e - s)};
        }
    } else {
        for (uint32_t i = 0; i < nblocks; ++i) {
            uint64_t s = (fsize * i) / nblocks;
            uint64_t e = (fsize * (i + 1)) / nblocks;
            ranges[i] = {s, (uint32_t)(e - s)};
        }
    }

    std::vector<EncodedBlock> comp_blocks(nblocks);
    int nworkers = large_deterministic_layout
        ? (int)std::min<uint32_t>(nblocks, (uint32_t)std::max(1, threads / 2))
        : (int)std::min<uint32_t>((uint32_t)threads, nblocks);
    std::vector<int> bwt_threads(nblocks, std::max(1, threads / std::max(1, nworkers)));
    if (large_deterministic_layout && nblocks > 1 && nblocks <= (uint32_t)nworkers && fsize != 0) {
        std::vector<double> ideal(nblocks);
        int assigned = 0;
        for (uint32_t i = 0; i < nblocks; ++i) {
            ideal[i] = (double)threads * (double)ranges[i].len / (double)fsize;
            bwt_threads[i] = std::max(1, (int)ideal[i]);
            assigned += bwt_threads[i];
        }
        while (assigned < threads) {
            uint32_t best = 0;
            double deficit = -1.0;
            for (uint32_t i = 0; i < nblocks; ++i) {
                const double d = ideal[i] - (double)bwt_threads[i];
                if (d > deficit) {
                    deficit = d;
                    best = i;
                }
            }
            if (deficit <= 0.0) break;
            ++bwt_threads[best];
            ++assigned;
        }
        while (assigned > threads) {
            uint32_t best = nblocks;
            double excess = 0.0;
            for (uint32_t i = 0; i < nblocks; ++i) {
                if (bwt_threads[i] <= 1) continue;
                const double x = (double)bwt_threads[i] - ideal[i];
                if (best == nblocks || x > excess) {
                    excess = x;
                    best = i;
                }
            }
            if (best == nblocks) break;
            --bwt_threads[best];
            --assigned;
        }
    }
    if (seeded_layout) {
        std::atomic<int> compress_error{0};
        const uint32_t model_mem = ppmd_memory_for((uint32_t)std::min<uint64_t>(fsize, 0xffffffffULL));
        PpmdModelSnapshot root_snapshot;
        std::vector<uint8_t> root = compress_ppm_block_model(input_data, ranges[0].len, PPMD_ORDER,
                                                             model_mem, nullptr, &root_snapshot);
        if (root.empty()) compress_error.store(1);
        comp_blocks[0] = EncodedBlock{METHOD_PPM, std::move(root)};
        std::atomic<uint32_t> next_blk{1};
        auto compress_worker = [&]() {
            while (!compress_error.load()) {
                uint32_t bi = next_blk.fetch_add(1);
                if (bi >= nblocks) break;
                const uint8_t *src = input_data + ranges[bi].off;
                const uint32_t len = ranges[bi].len;
                std::vector<uint8_t> bits = compress_ppm_block_model(src, len, PPMD_ORDER, model_mem,
                                                                     &root_snapshot, nullptr);
                if (bits.empty()) {
                    compress_error.store(1);
                    break;
                }
                std::vector<uint8_t> payload;
                payload.reserve(bits.size() + 2);
                write_uleb128_u32(payload, 1);
                payload.insert(payload.end(), bits.begin(), bits.end());
                comp_blocks[bi] = EncodedBlock{METHOD_PPM_WARM, std::move(payload)};
            }
        };
        nworkers = (int)std::min<uint32_t>((uint32_t)threads, data_blocks);
        if (nworkers == 1) {
            compress_worker();
        } else {
            std::vector<std::thread> workers;
            workers.reserve(nworkers);
            for (int w = 0; w < nworkers; ++w) workers.emplace_back(compress_worker);
            for (auto &th : workers) th.join();
        }
        if (compress_error.load()) {
            result.error = "compression model allocation failed";
            return result;
        }
    } else {
        std::atomic<uint32_t> next_blk{0};
        auto compress_worker = [&]() {
            while (true) {
                uint32_t bi = next_blk.fetch_add(1);
                if (bi >= nblocks) break;
                const uint8_t *src = input_data + ranges[bi].off;
                uint32_t len = ranges[bi].len;
                comp_blocks[bi] = compress_block(src, len, fsize >= FAST_BWT_MIN_INPUT_SIZE, bwt_threads[bi], low_memory, force_store);
            }
        };
        if (nworkers == 1) {
            compress_worker();
        } else {
            std::vector<std::thread> workers;
            workers.reserve(nworkers);
            for (int w = 0; w < nworkers; ++w) workers.emplace_back(compress_worker);
            for (auto &th : workers) th.join();
        }
    }

    // Compact format-v4 framing.  One-block archives (the common case) omit
    // the redundant raw block length; all integer fields are canonical ULEB128.
    // This reduces fixed overhead from 29 B to typically 12 B for <=16 MiB input,
    // which matters on incompressible controls as well as the ratio scoreboard.
    std::vector<uint8_t> header;
    header.push_back('E');
    header.push_back('Z');
    header.push_back(FORMAT_VERSION);
    header.push_back(0); // flags/reserved
    write_uleb128_u64(header, fsize);
    write_uleb128_u32(header, nblocks);
    uint64_t total_comp = 0;
    for (uint32_t i = 0; i < nblocks; ++i) {
        if (nblocks > 1) write_uleb128_u32(header, ranges[i].len);
        write_uleb128_u32(header, (uint32_t)comp_blocks[i].payload.size());
        header.push_back(comp_blocks[i].method);
    }
    total_comp = header.size();
    for (uint32_t i = 0; i < nblocks; ++i) total_comp += comp_blocks[i].payload.size();

    result.archive = std::move(header);
    result.archive.reserve((size_t)total_comp);
    for (uint32_t i = 0; i < nblocks; ++i) {
        result.archive.insert(result.archive.end(), comp_blocks[i].payload.begin(), comp_blocks[i].payload.end());
    }

    if (!force_store) {
        const uint64_t max_raw_allowed = std::max<uint64_t>(
            2ull << 20, total_comp * LZP_ENTROPY_MAX_EXPANSION_RATIO + (1ull << 20));
        bool invalid_geometry = fsize > max_raw_allowed;
        for (uint32_t i = 0; i < nblocks && !invalid_geometry; ++i) {
            invalid_geometry = comp_blocks[i].method != METHOD_STORE &&
                !compressed_block_geometry_valid(ranges[i].len, comp_blocks[i].payload.size());
        }
        if (invalid_geometry) {
            // Store output is never the desired compression result, but it is
            // the conservative correctness fallback for extreme inputs whose
            // otherwise best lanes are outside the decoder's anti-bomb policy.
            return compress_buffer(input_data, input_size, threads, block_size, low_memory, true);
        }
    }

    result.ok = true;
    result.compressed_size = total_comp;
    result.blocks = nblocks;
    result.workers = nworkers;
    result.total_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return result;
}

struct DecompressResult {
    bool ok = false;
    std::string error;
    std::vector<uint8_t> data;
    uint64_t raw_size = 0;
    uint32_t blocks = 0;
    int workers = 1;
    double total_seconds = 0.0;
};

inline DecompressResult decompress_buffer(const uint8_t *comp, size_t csize, int threads) {
    DecompressResult result;
    if (!comp && csize != 0) {
        result.error = "null compressed buffer";
        return result;
    }
    g_runtime_threads.store(threads);
    auto t0 = std::chrono::steady_clock::now();
    if (csize < 6 || comp[0] != 'E' || comp[1] != 'Z') {
        std::fprintf(stderr, "invalid LZP archive\n");
        return result;
    }
    if (comp[2] != FORMAT_VERSION) {
        std::fprintf(stderr, "unsupported format version %u\n", comp[2]);
        return result;
    }
    if (comp[3] != 0) {
        std::fprintf(stderr, "unsupported archive flags %u\n", comp[3]);
        return result;
    }
    const uint8_t *hp = comp + 4;
    const uint8_t *hend = comp + csize;
    uint64_t raw_size = 0;
    uint32_t nblocks = 0;
    if (!read_uleb128_u64(hp, hend, raw_size) || !read_uleb128_u32(hp, hend, nblocks) || nblocks == 0) {
        std::fprintf(stderr, "truncated archive header\n");
        return result;
    }

    const uint64_t min_entry_bytes = nblocks > 1 ? 3u : 2u;
    if ((uint64_t)nblocks * min_entry_bytes > (uint64_t)(hend - hp)) {
        std::fprintf(stderr, "truncated archive block table\n");
        return result;
    }
    if (raw_size > (uint64_t)std::numeric_limits<size_t>::max()) {
        std::fprintf(stderr, "archive output too large\n");
        return result;
    }
    const uint64_t max_raw_allowed = std::max<uint64_t>(
        2ull << 20, (uint64_t)csize * LZP_ENTROPY_MAX_EXPANSION_RATIO + (1ull << 20));
    if (raw_size > max_raw_allowed) {
        std::fprintf(stderr, "implausible archive expansion\n");
        return result;
    }
    struct BlockMeta { uint64_t raw_off; uint32_t raw_len; size_t comp_off; uint32_t comp_len; uint8_t method; };
    std::vector<BlockMeta> metas(nblocks);
    uint64_t roff = 0;
    for (uint32_t i = 0; i < nblocks; ++i) {
        uint64_t rl64 = raw_size;
        if (nblocks > 1 && !read_uleb128_u64(hp, hend, rl64)) {
            std::fprintf(stderr, "truncated archive block table\n");
            return result;
        }
        uint64_t cl64 = 0;
        if (!read_uleb128_u64(hp, hend, cl64) || hp >= hend || rl64 > 0xffffffffULL || cl64 > 0xffffffffULL) {
            std::fprintf(stderr, "truncated archive block table\n");
            return result;
        }
        const uint8_t method = *hp++;
        if (method > METHOD_BWT || (method == METHOD_STORE && cl64 != rl64) ||
            (method != METHOD_STORE && method != METHOD_RLE && !entropy_block_geometry_valid((uint32_t)rl64, (uint32_t)cl64)) ||
            rl64 > raw_size - roff) {
            std::fprintf(stderr, "corrupt archive block table\n");
            return result;
        }
        metas[i] = {roff, (uint32_t)rl64, 0, (uint32_t)cl64, method};
        roff += rl64;
    }
    size_t coff = (size_t)(hp - comp);
    for (uint32_t i = 0; i < nblocks; ++i) {
        metas[i].comp_off = coff;
        coff += metas[i].comp_len;
    }
    if (roff != raw_size || coff != csize) {
        std::fprintf(stderr, "corrupt archive block table\n");
        return result;
    }

    std::vector<uint32_t> warm_donor(nblocks, 0xffffffffu);
    std::vector<uint32_t> warm_skip(nblocks, 0);
    std::vector<uint8_t> has_dependents(nblocks, 0);
    for (uint32_t i = 0; i < nblocks; ++i) {
        if (metas[i].method != METHOD_PPM_WARM) continue;
        const uint8_t *p = comp + metas[i].comp_off;
        const uint8_t *end = p + metas[i].comp_len;
        uint32_t tag = 0;
        if (!read_uleb128_u32(p, end, tag) || tag == 0 || tag - 1 >= i) {
            std::fprintf(stderr, "corrupt archive block table\n");
            return result;
        }
        warm_donor[i] = tag - 1;
        warm_skip[i] = (uint32_t)(p - (comp + metas[i].comp_off));
        has_dependents[warm_donor[i]] = 1;
    }

    bool has_bwt_block = false;
    for (const BlockMeta &m : metas) has_bwt_block = has_bwt_block || m.method == METHOD_BWT;

    result.data.resize((size_t)raw_size);
    uint8_t *out = result.data.data();
    std::atomic<int> decode_error{0};
    const int bwt_workers = (int)std::min<uint32_t>(nblocks, (uint32_t)std::max(1, threads / 2));
    int nworkers = has_bwt_block ? bwt_workers : (int)std::min<uint32_t>((uint32_t)threads, nblocks);
    std::vector<int> bwt_threads(nblocks, std::max(1, threads / std::max(1, nworkers)));
    if (has_bwt_block && nblocks > 1 && nblocks <= (uint32_t)nworkers && raw_size != 0) {
        std::vector<double> ideal(nblocks);
        int assigned = 0;
        for (uint32_t i = 0; i < nblocks; ++i) {
            ideal[i] = (double)threads * (double)metas[i].raw_len / (double)raw_size;
            bwt_threads[i] = std::max(1, (int)ideal[i]);
            assigned += bwt_threads[i];
        }
        while (assigned < threads) {
            uint32_t best = 0;
            double deficit = -1.0;
            for (uint32_t i = 0; i < nblocks; ++i) {
                const double d = ideal[i] - (double)bwt_threads[i];
                if (d > deficit) {
                    deficit = d;
                    best = i;
                }
            }
            if (deficit <= 0.0) break;
            ++bwt_threads[best];
            ++assigned;
        }
        while (assigned > threads) {
            uint32_t best = nblocks;
            double excess = 0.0;
            for (uint32_t i = 0; i < nblocks; ++i) {
                if (bwt_threads[i] <= 1) continue;
                const double x = (double)bwt_threads[i] - ideal[i];
                if (best == nblocks || x > excess) {
                    excess = x;
                    best = i;
                }
            }
            if (best == nblocks) break;
            --bwt_threads[best];
            --assigned;
        }
    }
    std::vector<std::unique_ptr<PpmdModelSnapshot>> snapshots(nblocks);
    const uint32_t shared_model_mem = ppmd_memory_for((uint32_t)std::min<uint64_t>(raw_size, 0xffffffffULL));

    auto decode_one = [&](uint32_t bi) {
        const auto &m = metas[bi];
        bool ok = false;
        PpmdModelSnapshot *snap_out = nullptr;
        if (has_dependents[bi]) {
            snapshots[bi] = std::make_unique<PpmdModelSnapshot>();
            snap_out = snapshots[bi].get();
        }
        if (m.method == METHOD_STORE) {
            ok = (m.comp_len == m.raw_len);
            if (ok) std::memcpy(out + m.raw_off, comp + m.comp_off, m.raw_len);
        } else if (m.method == METHOD_PPM) {
            if (has_dependents[bi]) {
                ok = decompress_ppm_block_model(comp + m.comp_off, m.comp_len,
                                                out + m.raw_off, m.raw_len, PPMD_ORDER,
                                                shared_model_mem, nullptr, snap_out);
            } else {
                ok = decompress_ppm_block(comp + m.comp_off, m.comp_len,
                                          out + m.raw_off, m.raw_len);
            }
        } else if (m.method == METHOD_PPM_WARM) {
            const uint32_t donor = warm_donor[bi];
            const uint32_t skip = warm_skip[bi];
            const PpmdModelSnapshot *warm = donor < nblocks ? snapshots[donor].get() : nullptr;
            ok = warm && skip <= m.comp_len &&
                 decompress_ppm_block_model(comp + m.comp_off + skip, m.comp_len - skip,
                                            out + m.raw_off, m.raw_len, PPMD_ORDER,
                                            shared_model_mem, warm, snap_out);
        } else if (m.method == METHOD_RLE) {
            ok = rle_decode(comp + m.comp_off, m.comp_len,
                            out + m.raw_off, m.raw_len);
        } else if (m.method == METHOD_PPM_E8E9) {
            ok = decompress_ppm_block(comp + m.comp_off, m.comp_len,
                                      out + m.raw_off, m.raw_len);
            if (ok) e8e9_transform_in_place(out + m.raw_off, m.raw_len, true);
        } else if (m.method == METHOD_LZ) {
            ok = decompress_lz_block(comp + m.comp_off, m.comp_len,
                                     out + m.raw_off, m.raw_len);
        } else if (m.method == METHOD_HYBRID) {
            ok = decompress_hybrid_zip_block(comp + m.comp_off, m.comp_len,
                                             out + m.raw_off, m.raw_len);
        } else if (m.method == METHOD_LZ_E8E9) {
            ok = decompress_lz_block(comp + m.comp_off, m.comp_len,
                                     out + m.raw_off, m.raw_len);
            if (ok) e8e9_transform_in_place(out + m.raw_off, m.raw_len, true);
        } else if (m.method == METHOD_ZIPRECOMP) {
            ok = decompress_hybrid_ziprecomp_block(comp + m.comp_off, m.comp_len,
                                                   out + m.raw_off, m.raw_len, threads);
        } else if (m.method == METHOD_U16RASTER) {
            ok = decompress_u16raster_block(comp + m.comp_off, m.comp_len,
                                            out + m.raw_off, m.raw_len);
        } else if (m.method == METHOD_COLUMNAR) {
            ok = decompress_columnar_block(comp + m.comp_off, m.comp_len,
                                           out + m.raw_off, m.raw_len);
        } else if (m.method == METHOD_QRECORD) {
            ok = decompress_qrecord_block(comp + m.comp_off, m.comp_len,
                                          out + m.raw_off, m.raw_len);
        } else if (m.method == METHOD_RASTER2D) {
            ok = decompress_raster2d_block(comp + m.comp_off, m.comp_len,
                                           out + m.raw_off, m.raw_len);
        } else if (m.method == METHOD_VARREC) {
            ok = decompress_varrec_block(comp + m.comp_off, m.comp_len,
                                         out + m.raw_off, m.raw_len);
        } else if (m.method == METHOD_BWT) {
            ok = decompress_bwt_block(comp + m.comp_off, m.comp_len,
                                      out + m.raw_off, m.raw_len, bwt_threads[bi]);
        } else if (m.method == METHOD_SUBWORD_PPM) {
            ok = decompress_subword_ppm_block(comp + m.comp_off, m.comp_len,
                                              out + m.raw_off, m.raw_len);
        }
        if (!ok) decode_error.store(1);
    };

    std::vector<uint8_t> done(nblocks, 0);
    uint32_t done_count = 0;
    bool dependency_error = false;
    while (done_count < nblocks && !decode_error.load()) {
        std::vector<uint32_t> ready;
        for (uint32_t i = 0; i < nblocks; ++i) {
            if (done[i]) continue;
            if (metas[i].method == METHOD_PPM_WARM && !done[warm_donor[i]]) continue;
            ready.push_back(i);
        }
        if (ready.empty()) {
            dependency_error = true;
            break;
        }
        std::atomic<uint32_t> next_ready{0};
        auto decode_worker = [&]() {
            while (!decode_error.load()) {
                const uint32_t ri = next_ready.fetch_add(1);
                if (ri >= ready.size()) break;
                decode_one(ready[ri]);
            }
        };
        const int wave_workers = (int)std::min<size_t>((size_t)nworkers, ready.size());
        if (wave_workers == 1) {
            decode_worker();
        } else {
            std::vector<std::thread> workers;
            workers.reserve(wave_workers);
            for (int w = 0; w < wave_workers; ++w) workers.emplace_back(decode_worker);
            for (auto &th : workers) th.join();
        }
        for (uint32_t bi : ready) done[bi] = 1;
        done_count += (uint32_t)ready.size();
    }
    if (dependency_error) {
        std::fprintf(stderr, "corrupt archive block table\n");
        return result;
    }
    if (decode_error.load()) {
        std::fprintf(stderr, "corrupt compressed payload\n");
        return result;
    }

    result.ok = true;
    result.raw_size = raw_size;
    result.blocks = nblocks;
    result.workers = nworkers;
    result.total_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return result;
}
} // namespace pipr_lzp
