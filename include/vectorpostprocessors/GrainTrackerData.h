/**********************************************************************/
/*                     DO NOT MODIFY THIS HEADER                      */
/*            Marlin, a Fourier spectral solver for MOOSE             */
/*                                                                    */
/*            Copyright 2024 Battelle Energy Alliance, LLC            */
/*                        ALL RIGHTS RESERVED                         */
/**********************************************************************/

#pragma once

#include "GeneralVectorPostprocessor.h"

class GrainTracker;
class GrainProperty;
class TensorProblem;

/**
 * Per-grain table of a GrainTracker: persistent id, parent id, order parameter,
 * volume, centroid, and the values of GrainProperty objects, one row per grain
 * in ascending order of the persistent id. The table never shrinks: when the
 * number of grains decreases it is padded with rows of grain id -1.
 */
class GrainTrackerData : public GeneralVectorPostprocessor
{
public:
  static InputParameters validParams();

  GrainTrackerData(const InputParameters & parameters);

  virtual void initialize() override {}
  virtual void execute() override;
  virtual void finalize() override {}

protected:
  TensorProblem & _tensor_problem;
  const GrainTracker & _grain_tracker;
  std::vector<GrainProperty *> _properties;

  VectorPostprocessorValue & _id;
  VectorPostprocessorValue & _parent;
  VectorPostprocessorValue & _op;
  VectorPostprocessorValue & _volume;
  std::vector<VectorPostprocessorValue *> _centroid;
  /// one vector per property component
  std::vector<std::vector<VectorPostprocessorValue *>> _property_vectors;
};
