#ifndef CIRCOM_CALCWIT_H
#define CIRCOM_CALCWIT_H

#include <mutex>
#include <condition_variable>
#include <functional>
#include <atomic>
#include <memory>

#include "circom.hpp"
#include "fr.hpp"

#define NMUTEXES 32 //512

u64 fnv1a(std::string s);

// The memory a witness solves in, which the next witness of the same circuit reuses (main.cpp keeps
// it between calls). signalValues needs no clearing: which signals a solve writes does not depend on
// its inputs (circom assigns no signal under a condition or bound it does not know at compile time),
// so one no solve writes keeps the zero it was allocated with. A solve that completes leaves no
// component holding memory but main, whose arrays release frees.
struct Circom_Buffers {
  FrElement *signalValues = nullptr;
  Circom_Component *componentMemory = nullptr;
};

void freeBuffers(Circom_Buffers buffers);

class Circom_CalcWit {

  bool *inputSignalAssigned;
  uint inputSignalAssignedCounter;

  Circom_Circuit *circuit;

public:

  FrElement *signalValues;
  Circom_Component* componentMemory;
  FrElement* circuitConstants; 
  std::map<u32,IOFieldDefPair> templateInsId2IOSignalInfo; 
  IOFieldDefPair* busInsId2FieldInfo;
  std::string* listOfTemplateMessages; 

  // parallelism
  std::mutex numThreadMutex;
  std::condition_variable ntcvs;
  int numThread;

  int maxThread;

  std::atomic<bool> errorOccurred{false};

  // Functions called by the circuit
  // Solves in `buffers`, or in new ones where they are null.
  Circom_CalcWit(Circom_Circuit *aCircuit, uint numTh = NMUTEXES, Circom_Buffers buffers = {});
  ~Circom_CalcWit();

  // Hands the buffers back once the solve completed, for another witness: the ctx no longer owns them.
  Circom_Buffers release();

  // Public functions
  void setInputSignal(u64 h, uint i, FrElement &val);
  void tryRunCircuit();
  
  u64 getInputSignalSize(u64 h);

  inline uint getRemaingInputsToBeSet() {
    return inputSignalAssignedCounter;
  }
  
  inline void getWitness(uint idx, PFrElement val) {
    Fr_copy(val, &signalValues[circuit->witness2SignalList[idx]]);
  }

  std::string getTrace(u64 id_cmp);

  std::string generate_position_array(uint* dimensions, uint size_dimensions, uint index);

private:
  
  uint getInputSignalHashPosition(u64 h);

};

typedef void (*Circom_TemplateFunction)(uint __cIdx, Circom_CalcWit* __ctx); 

#endif // CIRCOM_CALCWIT_H
