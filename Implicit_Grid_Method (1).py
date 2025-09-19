#!/usr/bin/env python
# coding: utf-8

# In[2]:


import numpy as np
import matplotlib.pyplot as plt
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import spsolve
from scipy.linalg import solve_banded
import matplotlib.colors as mcolors
from matplotlib.ticker import MaxNLocator
import sys
import time
#import GraphBroker #local file
import enum

checkValues = True
#Simple parse of command line params into a dictionary
cmdLineParams = {}
for param in sys.argv[1:]:
    arg = param.split("=", 1)
    first, second = arg if len(arg) == 2 else (arg[0], "")
    cmdLineParams[first] = second

# Parameters
Lx = 20000.
Lz = 1000.
#Lx = 1.#8.#8000.
#Lz = 1. #1000.
Nx = 300#5#350#100+1 #Needs to be 1 more than Single Turbine value
Nx = int(cmdLineParams.get("Nx", Nx))
Nz = 180#4#600#10+1 #Needs to be 3 more than Single Turbine value
Nz = int(cmdLineParams.get("Nz", Nz))
Uwind = 20.0
UWindType = "log" #One of "log", "constant" or "parabolic"
UWindType = cmdLineParams.get("UWindType", UWindType)
TurbineType = "farm" #one of "single" or "farm" or "farms"
TurbineType = cmdLineParams.get("TurbineType", TurbineType)
ShowGraphs = True#False
ShowGraphs = cmdLineParams.get("ShowGraphs", str(ShowGraphs)) == "True"
SliceGraphs = "none" #one of "none", "u" (u&v) or "both" (u,v & U0+u)
SliceGraphs = cmdLineParams.get("SliceGraphs", SliceGraphs)
WriteGraphDataToFile = False
WriteGraphDataToFile = cmdLineParams.get("WriteGraphDataToFile",
                                         str(WriteGraphDataToFile)) == "True"
DoPrint = False
DoPrint = cmdLineParams.get("DoPrint", str(DoPrint)) == "True"

MatrixDebug=False#True. Only switch on for v small values of Nx and Nz!
MatrixDebug = cmdLineParams.get("MatrixDebug", str(MatrixDebug)) == "True"
PeriodicBC = False #periodic boundary conditions in x dimension
PeriodicBC = cmdLineParams.get("PeriodicBC", str(PeriodicBC)) == "True"
AltBC1 = True #alternative BC1 ie rather than du/dx = 0, do du/dz=0 at z=h
AltBC1 = cmdLineParams.get("AltBC1", str(AltBC1)) == "True"
AltBC2 = True #alternative BC2 ie rather than d2u/dz2 = 0, use du/dz=0 at z=h
AltBC2 = cmdLineParams.get("AltBC2", str(AltBC2)) == "True"

UniformGridDensity = False
UniformGridDensity = cmdLineParams.get("UniformGridDensity",
                                       str(UniformGridDensity)) == "True"
HorizDensityFrac = 0.5
VertDensityFrac = 0.75
denserGridXStart = 4500
denserGridXEnd = 7500
denserGridZEnd = 400 #denserGridZStart is 0
if UniformGridDensity:
    x = np.linspace(0, Lx, Nx)
    z = np.linspace(0, Lz, Nz)
    dx = Lx / (Nx-1)
    dz = Lz / (Nz-1)
else:
    #how many points in the denser grid
    denserGridXNumPts = int(Nx*HorizDensityFrac)
    denserGridZNumPts = int(Nz*VertDensityFrac)
    #how many points in the grid to the left of the denser grid
    LHSGridXNumPts = int(denserGridXStart * (Nx-denserGridXNumPts)/
                         (Lx-(denserGridXEnd-denserGridXStart)))
    #how many points in the grid to the right of the denser grid
    RHSGridXNumPts = Nx - denserGridXNumPts - LHSGridXNumPts
    AboveGridZNumPts = Nz - denserGridZNumPts
    x1 = np.linspace(0, denserGridXStart, LHSGridXNumPts, endpoint=False)
    x2 = np.linspace(denserGridXStart, denserGridXEnd, denserGridXNumPts,
                     endpoint=False)
    x3 = np.linspace(denserGridXEnd, Lx, RHSGridXNumPts)
    x = np.concatenate((x1, x2, x3))
    z1 = np.linspace(0, denserGridZEnd, denserGridZNumPts, endpoint=False)
    z2 = np.linspace(denserGridZEnd, Lz, AboveGridZNumPts)
    z = np.concatenate((z1, z2))
    print("denserGridXNumPts=",denserGridXNumPts,"LHSGridXNumPts=",
          LHSGridXNumPts, "RHSGridXNumPts", RHSGridXNumPts)
    print("denserGridZNumPts=",denserGridZNumPts,"AboveGridZNumPts=",
          AboveGridZNumPts)
    # print("x1=",x1)
    # print("x2=",x2)
    # print("x3=",x3)
    # print("z1=",z1)
    # print("z2=",z2)
    # raise Exception("Stop")
    dx="N/A"
    dz=dx
v= 10
xScaleFactor1 = 1*Lx/20000#to do: simplify this. Actually should prob be removed
xScaleFactor100 = 100*Lx/20000
zScaleFactor10 = 10*Lz/1000
zScaleFactor40 = 40*Lz/1000
NxScaleFactor = Nx/2025. #for adjusting graphs when Nx!=2025
NzScaleFactor = Nx/1200. #for adjusting graphs when Nz!=1200

 # Grids
xx, zz = np.meshgrid(x, z, indexing='ij')

if UWindType == "constant":
    ##Constant U0
    U0 = Uwind/2.* np.ones((Nx, Nz))   # Background velocity
    dU0 = np.zeros((Nx , Nz))
elif UWindType == "log":
    aa = 2
    bb = 1
    U0 = np.transpose(Uwind * np.log((np.transpose(zz))/aa+bb) /
                      np.log((zz[:,-2])/aa))
    dU0 = np.transpose(Uwind/np.log(zz[:,-2]/aa)/(np.transpose(zz)/aa+bb)/aa)
elif UWindType == "parabolic":
    # ##U0 parabolic
    U0 = np.transpose(Uwind * np.sqrt(np.transpose(zz)+0.5) /
                      np.sqrt(zz[:,-2]))  # Background velocity
    dU0 = np.transpose(Uwind/np.sqrt(zz[:,-2])/2 *
                       (np.transpose(zz)+0.5)**(-1./2.))
else:
    raise Exception("Unknown UWindType: ", UWindType)

#forcing
if TurbineType == "single":
    #R = 30
    f_c = 0.008# * 100
    #sig_x = 100
    #sig_z = 10
    #z_hub = Lz/2 #500
    #z_hub = 500
    #x_t = Lx / 4
    #x_t = Lx / 2
    sig_x = xScaleFactor100 # Spread of Gaussian in the turbine force in x direction
    sig_z = zScaleFactor10  # Spread of Gaussian in the turbine force in z direction
    z_hub = zScaleFactor40
    x_t = Lx/4

    f = f_c * U0**2         * np.exp(-((xx - x_t)**2) / (sig_x**2))         * np.exp(-((zz - z_hub)**2) / (sig_z**2))
elif TurbineType == "farm":
    f_c = 0.005
    xt0 = 5000 #Start of wind farm in x direction
    xtL = 6000 #End of wind farm in x direction
    zt = 40 #Turbine hub height
    smth_x = 200
    smth_z = 10
    f = f_c * U0**2 * (
        (np.tanh((xx - xt0)/smth_x) - np.tanh((xx - xtL)/smth_x))
        * np.exp(-(zz-zt)**2/(smth_z**2)))
    df_dz = 2*f_c * U0 * (dU0 - (1./smth_z**2) * U0 * (zz-zt)) * (np.tanh((xx-xt0)/smth_x) - np.tanh((xx-xtL)/smth_x))*np.exp(-(zz-zt)**2/smth_z**2)
elif TurbineType == "farms":
    f_c = 0.005
    xt0 = 5000 #Start of wind farm in x direction
    xtL = 6000 #End of wind farm in x direction
    xt02 = 7500
    xtL2 = 8500
    zt = 40 #Turbine hub height
    smth_x = 200
    smth_z = 10
    f = f_c * U0**2 * (
        (np.tanh((xx - xt0)/smth_x) - np.tanh((xx - xtL)/smth_x))
        * np.exp(-(zz-zt)**2/(smth_z**2))) + f_c * U0**2 * (
        (np.tanh((xx - xt02)/smth_x) - np.tanh((xx - xtL2)/smth_x))
        * np.exp(-(zz-zt)**2/(smth_z**2)))
    df_dz = 2*f_c * U0 * (dU0 - (1./smth_z**2) * U0 * (zz-zt)) * (np.tanh((xx-xt0)/smth_x) - np.tanh((xx-xtL)/smth_x))*np.exp(-(zz-zt)**2/smth_z**2)
else:
    raise Exception("Unknown : TurbineType", TurbineType)

# print("f_c:", f_c, "x_t:", x_t, "sig_x:", sig_x, "z_hub:", z_hub, "sig_z:",
#       sig_z)
# print("dx=", dx,"dz=", dz);
# print("U0\n:", U0)
# print("dU0/dz\n:", dU0)
# print("x\n:", x)
# print("xx\n:", xx)
# print("z\n:", z)
# print("zz\n:", zz)
# print("zz[:,-2]\n:", zz[:,-2])
# print("f:\n", f)

#the 3 variables in our PDEs
class Variable(enum.IntEnum):
    P = 0,
    W = 1,
    U = 2

numVars = len(Variable) # ie 3 (p, w u)

#the two dimensions of our PDEs
class Dimension:
    X = 0,
    Z = 1
    
#Utility function. Calculates distances to preceding and next grid point
#in specified dimension from position in grid given by (iIdx, jIdx)
def calc_h1_h2(iIdx, jIdx, dimensionChoice):
    if dimensionChoice == Dimension.X:
        if iIdx == 0 or iIdx == Nx-1: #sanity check
            raise Exception("Off grid!")
        return x[iIdx] - x[iIdx-1], x[iIdx+1] - x[iIdx]
    if jIdx == 0 or jIdx == Nz-1: #sanity check
        raise Exception("Off grid!")
    return z[jIdx] - z[jIdx-1], z[jIdx+1] - z[jIdx]

    
#Create our own wrapper to allow easy switching between using a banded matrix
#and a sparse matrix. Using a banded matrix is faster but a sparse matrix may
#use less memory
class SparseBandedMatrix: # always square
    def __init__(self, numRows, maxNumEntries, axisWithAdjacentValues):
        self.useBandedMatrix = True #False means use sparse matrix
        self.sparseMatrix = None# this is built later, if needed
        self.bandedMatrix = None# this is built later, if needed
        self.numRows = numRows
        self.nbBandsLower = 0 #calculated later
        self.nbBandsUpper = 0 #calculated later
        self.maxNumEntries = maxNumEntries
        #we'll just collect the values and where they are supposed to go in
        #the matrix before the matrix is actually built
        self.rowIndexes = np.zeros(maxNumEntries, dtype=int)
        self.colIndexes = np.zeros(maxNumEntries, dtype=int)
        self.entries = np.zeros(maxNumEntries)
        self.numEntries = 0 #  a count of how many values have been added
        #axisWithAdjacentValues controls how the 2D grid is flattened.
        #if axisWithAdjacentValues = Dimension.X then we count along the x-axis
        #for a constant value of z before repeating for the next value of z
        self.axisWithAdjacentValues = axisWithAdjacentValues
        self.minAdjRow = numRows #for calculating nbBandsLower
        self.maxAdjRow = 0 #for calculating nbBandsUpper
        #maxNbBands is used for sanity checking. Shouldn't be accessing values
        #of p,u,w more than 1 step away in either x or z dimension
        self.maxNbBands = numVars-1 + numVars * (
            Nx if axisWithAdjacentValues == Dimension.X else Nz)
        
    #returns (i, j, Variable) for given matrix row
    def rowToIndexPairAndVariable(self, rowOfMatrix):
        currentVar = rowOfMatrix % numVars
        if self.axisWithAdjacentValues == Dimension.X:
            jIdx = (rowOfMatrix-currentVar) // (Nx*numVars) 
            iIdx = (rowOfMatrix-currentVar-jIdx*Nx*numVars)//numVars
        else:
            iIdx = (rowOfMatrix-currentVar) // (Nz*numVars) 
            jIdx = (rowOfMatrix-currentVar-iIdx*Nz*numVars)//numVars
        return iIdx, jIdx, currentVar

    #essentially inverse of rowToIndexPairAndVariable but for first row of
    #matrix corresponding to the index pair
    def indexPairToRow(self, iIdx, jIdx):
        if self.axisWithAdjacentValues == Dimension.X:
            return iIdx*numVars + jIdx*Nx*numVars
        else:
            return jIdx*numVars + iIdx*Nz*numVars

    #what column offset is needed to access a variable offset by 1 in the
    #specified dimension
    def dimensionOffsetForColumn(self, dimensionChoice): #type enum Dimension
        #first see if we want the dimension where values are adjacent
        if (dimensionChoice == Dimension.X and 
           self.axisWithAdjacentValues == Dimension.X) or \
           (dimensionChoice == Dimension.Z and 
            self.axisWithAdjacentValues == Dimension.Z):
            return numVars
        #if not, then it's an offset of Nx*numVars or Nz*numVars
        if self.axisWithAdjacentValues == Dimension.X:
            return Nx*numVars
        else:
            return Nz*numVars
        
    # set a value in the matrix.
    def setEntry(self, row, col, value):
        #do some obvious sanity checking first
        if self.numEntries == self.maxNumEntries:
            raise Exception(f"Max number {self.maxNumEntries} reached")
        if row < 0 or col < 0 or row >= self.numRows or col >= self.numRows:
            raise Exception("Index out of bounds")
        #check that the specified (row, column) would fit into the
        #banded matrix
        adjRow = row-col
        nbBMRows = 2 * self.maxNbBands + 1
        if self.maxNbBands+adjRow < 0 or self.maxNbBands+adjRow >= nbBMRows:
            raise Exception(f"Adjusted Index {adjRow} "
                            "out of bounds for bounded matrix")
        #we can do a bit better by actually monitoring the exact size needed
        #for the bounded matrix
        self.minAdjRow = min(self.minAdjRow, adjRow)
        self.maxAdjRow = max(self.maxAdjRow, adjRow)
        #we just record the (row, col) and value for now
        self.rowIndexes[self.numEntries] = row
        self.colIndexes[self.numEntries] = col
        self.entries[self.numEntries] = value
        self.numEntries = self.numEntries+1

    #Utility function. Calculates distance to preceding (if fromPrecedingPoint
    #is True) or next grid point (if fromPrecedingPoint is False)
    #in specified dimension from position in grid given by (iIdx, jIdx)
    def calc_h1(self, iIdx, jIdx, dimensionChoice, fromPrecedingPoint):
        if dimensionChoice == Dimension.X:
            if (iIdx == 0 and fromPrecedingPoint) or                (iIdx == Nx-1 and not fromPrecedingPoint): #sanity check
                raise Exception("Off grid!")
            if fromPrecedingPoint:
                return x[iIdx] - x[iIdx-1]
            return x[iIdx+1] - x[iIdx]
        if (jIdx == 0 and fromPrecedingPoint) or            (jIdx == Nz-1 and not fromPrecedingPoint): #sanity check
            raise Exception("Off grid!")
        if fromPrecedingPoint:
            return z[jIdx] - z[jIdx-1]
        return z[jIdx+1] - z[jIdx]
        
    #add coefficients to the matrix for a two sided first derivative for the
    #specified variable in the specified dimension
    def addFirstDerivTwoSided(
            self,
            rowOfMatrix,
            variableForDeriv, #type is the enum Variable
            dimensionChoice, #type is the enum Dimension
            scalingFactor = 1.0):#scale matrix entries by this
        #translate the row back into our triple
        iIdx, jIdx, currentVar = self.rowToIndexPairAndVariable(rowOfMatrix)
        h1, h2 = calc_h1_h2(iIdx, jIdx, dimensionChoice)
        #get column adjustment needed for which dimension derivative is in
        dimOffset = self.dimensionOffsetForColumn(dimensionChoice)
        #get column adjustment needed for requested variable
        varOffset = variableForDeriv - currentVar
        #f'(x)=h1f(x+h2)/(h2(h1+h2))-(h1-h2)f(x)/(h1h2) - h2f(x-h1)/(h1(h1+h2))
        self.setEntry(rowOfMatrix, rowOfMatrix+dimOffset+varOffset,
                      scalingFactor*h1/(h2*(h1+h2))) #set coeff for f(x+h2) term
        self.setEntry(rowOfMatrix, rowOfMatrix+varOffset,
                      -scalingFactor*(h1-h2)/(h1*h2)) #set coeff for f(x) term
        self.setEntry(rowOfMatrix, rowOfMatrix-dimOffset+varOffset,
                      -scalingFactor*h2/(h1*(h1+h2)))#set coeff for f(x-h1) term
        
    #add coefficients to the matrix for a one sided first derivative for the
    #specified variable in the specified dimension. If usePrecedingPoint is
    #true then the derivative is calulated using f(x-h) and f(x), otherwise
    #f(x+h) and f(x) are used.
    def addFirstDerivOneSided(
            self,
            rowOfMatrix,
            variableForDeriv, #type is the enum Variable
            dimensionChoice, #type is the enum Dimension
            usePrecedingPoint,
            scalingFactor = 1.0):#scale matrix entries by this
        #translate the row back into our triple
        iIdx, jIdx, currentVar = self.rowToIndexPairAndVariable(rowOfMatrix)
        sideAdj = -1 if usePrecedingPoint else 1
        h1 = self.calc_h1(iIdx, jIdx, dimensionChoice, usePrecedingPoint)
        alpha = 1.0/h1
        #get column adjustment needed for which dimension derivative is in
        dimOffset = sideAdj*self.dimensionOffsetForColumn(dimensionChoice)
        #get column adjustment needed for requested variable
        varOffset = variableForDeriv - currentVar
        self.setEntry(rowOfMatrix, rowOfMatrix+varOffset,
                      -scalingFactor*sideAdj*alpha) #set coeff for f(x)
        #then handle coeff for f(x+h) or f(x-h) term
        self.setEntry(rowOfMatrix, rowOfMatrix+varOffset+dimOffset,
                      scalingFactor*sideAdj*alpha)
        
    #add coefficients to the matrix for a two sided first derivative for the
    #specified variable in the specified dimension
    def addSecondDeriv(self,
                       rowOfMatrix,
                       variableForDeriv, #type is the enum Variable
                       dimensionChoice,  #type is the enum Dimension
                       scalingFactor,    #scale matrix entries by this
                       isFirstDerivZero = False): #if true, simplify formula
        #translate the row back into our triple
        iIdx, jIdx, currentVar = self.rowToIndexPairAndVariable(rowOfMatrix)
        #get column adjustment needed for which dimension derivative is in
        dimOffset = self.dimensionOffsetForColumn(dimensionChoice)
        #get column adjustment needed for requested variable
        varOffset = variableForDeriv - currentVar
        if isFirstDerivZero:
            if jIdx != Nz-1:
                raise Exception("isFirstDerivZero=True only supported for "+
                                "j = Nz-1")
            h1 = z[Nz-1]-z[Nz-2]
            #f''(x)=-2f(x)/(h1*h1)+2f(x-h1)/(h1*h1)
            self.setEntry(rowOfMatrix, rowOfMatrix+varOffset,
                          -scalingFactor*2.0/(h1*h1)) #entry for f(x)
            self.setEntry(rowOfMatrix, rowOfMatrix+varOffset-dimOffset,
                          scalingFactor*2.0/(h1*h1)) #f(x-h1) term
        else:
            h1, h2 = calc_h1_h2(iIdx, jIdx, dimensionChoice)
            #f''(x)=2f(x+h2)/(h2(h1+h2))-2f(x)/(h1h2)+2f(x-h1)/(h1(h1+h2))
            self.setEntry(rowOfMatrix, rowOfMatrix+varOffset+dimOffset,
                          scalingFactor*2.0/(h2*(h1+h2))) #f(x+h2) term
            self.setEntry(rowOfMatrix, rowOfMatrix+varOffset,
                          -scalingFactor*2.0/(h1*h2)) #entry for f(x)
            self.setEntry(rowOfMatrix, rowOfMatrix+varOffset-dimOffset,
                          scalingFactor*2.0/(h1*(h1+h2))) #f(x-h1) term
 
    #prints full n x n matrix out 
    def print(self):
        if self.useBandedMatrix:
            self.useBandedMatrix = False
            self.print()
            self.useBandedMatrix = True
        else:
            self.initialiseInternalMatrix()
            arr = self.sparseMatrix.toarray()
            for i in range(0, self.numRows):
                for j in range(0, self.numRows):
                    print(f"{arr[i,j]:.6f} ",end="");
                print();

    #Builds either the banded matrix or the sparse matrix using the values
    #passed in via calls to setEntry()
    def initialiseInternalMatrix(self):
        #only do something if it's not built yet
        if self.useBandedMatrix and self.bandedMatrix == None:
            #set our arrays to the right length
            self.rowIndexes.resize(self.numEntries)
            self.colIndexes.resize(self.numEntries)
            self.entries.resize(self.numEntries)
            self.nbBandsLower = self.maxAdjRow
            self.nbBandsUpper = -self.minAdjRow
            nbBMRows = self.nbBandsLower + self.nbBandsUpper + 1
            nbBMCols = self.numRows
            self.bandedMatrix = np.zeros((nbBMRows, nbBMCols))
            for row, col, val in zip(self.rowIndexes, self.colIndexes,
                                     self.entries):
                #see docs for layout of banded matrix.
                #Support multiple entries for same entry by summing them.
                self.bandedMatrix[self.nbBandsUpper+row-col, col] =                      self.bandedMatrix[self.nbBandsUpper+row-col, col] + val
        elif not self.useBandedMatrix and self.sparseMatrix == None:
            #set our arrays to the right length
            self.rowIndexes.resize(self.numEntries)
            self.colIndexes.resize(self.numEntries)
            self.entries.resize(self.numEntries)
            #call scipy.sparse function
            self.sparseMatrix = csr_matrix((self.entries,
                                           (self.rowIndexes, self.colIndexes)),
                                           shape = (self.numRows, self.numRows))

    # Solve the equation Ax = b where A is this matrix. Returns x
    def solve_eq_b(self, b):
        #build the banded matrix or the sparse matrix, if not already done
        self.initialiseInternalMatrix()
        start = time.time()
        if self.useBandedMatrix:
            #call scipy.linalg function
            x = solve_banded((self.nbBandsLower, self.nbBandsUpper),
                             self.bandedMatrix, b,
                             overwrite_ab=True, overwrite_b=True,)
        else:
            #call scipy.sparse.linalg function
            x= spsolve(self.sparseMatrix, b)
        end = time.time()
        print(f"Elapsed time to solve eqn: {end-start}s", file=sys.stderr)
        return x


#creates SparseBandedMatrix and single column vector (for RHS of matrix
#equation) and returns both
def initialiseMatrixAndVector():
    numRows = Nx * Nz * numVars
    #choose the way to flatten grid by minimising amount of memory the banded
    #matrix requires
    axisWithAdjacentValues = Dimension.X if Nx <= Nz else Dimension.Z
    matrix = SparseBandedMatrix(numRows,
                                numRows * 16, #max 16 entries per row
                                axisWithAdjacentValues) 
    b = np.zeros(numRows) #b has a lot of zeros, so make 0 the default value
    #the order of the variables is {p w u} in b ie values for p, w, u at
    #i=j=0, and then values for p, w, u at i=1, j=0 etc
    
    #Within the matrix, North refers to the positive z direction and
    #East is positive x direction. From within the matrix at a specific
    #{row, column}, -Nx*numVars columns takes
    #you South one step. -numVars columns takes you one step West.

    #Matrix has Nx * Nz * numVars rows (where numVars = 3).
    #In particular, for each (i,j) in [Nx,Nz] there are 3 rows. One for each
    #of the 3 PDEs.
    #First PDE is: dp/dx-U0*dw/dz+w*dU0/dz-vd2u/dz^2=-f
    #Second PDE is: dw/dx+(1/U0)*dp/dz = 0
    #Third PDE is: dw/dz+du/dx = 0
    
    #loop over the rows of the matrix in groups of numVars (ie 3)
    #rowIndex = 0 #i is row index into matrix and into column vector x
    for jIdx in range(0, Nz):
        for iIdx in range(0, Nx):
            rowIndex = matrix.indexPairToRow(iIdx, jIdx)
            #i'th row on single column matrix x is p, (i+1)'th row is w
            #(i+2)'th row is u
            if iIdx == 0 or (PeriodicBC and iIdx == Nx-1): # x = 0 boundary
                # p = 0,  w = 0, u = 0. So set diag entry to 1
                # (b is by default 0)
                matrix.setEntry(rowIndex, rowIndex+Variable.P, 1)
                matrix.setEntry(rowIndex+1, rowIndex+Variable.W, 1)
                matrix.setEntry(rowIndex+2, rowIndex+Variable.U, 1)
            elif jIdx == 0: # z = 0 boundary
                # dp/dz = 0, set matrix so that p1-p0 = 0
                matrix.addFirstDerivOneSided(rowIndex, Variable.P, Dimension.Z,
                                             False)
                matrix.setEntry(rowIndex+1, rowIndex+Variable.W, 1) # w = 0,
                matrix.setEntry(rowIndex+2, rowIndex+Variable.U, 1) # u = 0,
            elif jIdx == Nz-1: # z = h boundary
                # dp/dx+wdU0/dz=-f
                if iIdx == Nx-1: # special case for this corner
                    matrix.addFirstDerivOneSided(rowIndex, Variable.P,
                                                 Dimension.X, True)
                else:
                    matrix.addFirstDerivTwoSided(rowIndex, Variable.P,
                                                 Dimension.X)
                # w*dU0/dz term:
                matrix.setEntry(rowIndex, rowIndex+Variable.W, dU0[iIdx, jIdx])
                if AltBC2:
                    #rather than assume d2u/dz2 = 0, only use du/dz=0
                    matrix.addSecondDeriv(rowIndex, Variable.U,
                                          Dimension.Z, -v, True)
                    
                b[rowIndex] = -f[iIdx, jIdx]
                
                # dw/dz = 0, set matrix so that wS-w = 0
                matrix.addFirstDerivOneSided(rowIndex+1, Variable.W,
                                             Dimension.Z,
                                             True)
                if AltBC1:
                    #du/dz=0
                    matrix.addFirstDerivOneSided(rowIndex+2, Variable.U,
                                                 Dimension.Z,
                                                 True)
                else:
                    # du/dx = 0, set matrix so that uS-uN = 0
                    if iIdx == Nx-1: # special case for this corner
                        matrix.addFirstDerivOneSided(rowIndex+2, Variable.U,
                                                     Dimension.X,
                                                     True)
                    else:
                        matrix.addFirstDerivTwoSided(rowIndex+2, Variable.U,
                                                     Dimension.X)
            elif iIdx == Nx-1: # x = Lx boundary, excluding corners
                # Not sure whether to set d/dx = 0 for p,w,u or to leave "open"
                # This is for "open" ie just use 1 sided derivatives and reg eq
                # Row for 1st PDE:
                # -U0*dw/dz term:
                matrix.addFirstDerivTwoSided(rowIndex, Variable.W, Dimension.Z,
                                             -U0[iIdx, jIdx])
                # dp/dx (one sided derivative) term:
                matrix.addFirstDerivOneSided(rowIndex, Variable.P,
                                             Dimension.X, True)
                # w*dU0/dz term:
                matrix.setEntry(rowIndex, rowIndex+Variable.W, dU0[iIdx, jIdx])
                #-vd2u/dz^2 term:
                matrix.addSecondDeriv(rowIndex, Variable.U, Dimension.Z, -v)
                b[rowIndex] = -f[iIdx, jIdx]
                # Row for 2nd PDE:
                # (1/U0)*dp/dz term:
                matrix.addFirstDerivTwoSided(rowIndex+1, Variable.P,
                                             Dimension.Z,
                                             1.0/U0[iIdx, jIdx])
                # dw/dx term:
                matrix.addFirstDerivOneSided(rowIndex+1, Variable.W,
                                             Dimension.X, True)
                # Row for 3rd PDE:
                # dw/dz term:
                matrix.addFirstDerivTwoSided(rowIndex+2, Variable.W,
                                             Dimension.Z)
                # du/dx (one sided derivative) term:
                matrix.addFirstDerivOneSided(rowIndex+2, Variable.U,
                                             Dimension.X, True)
            else: # general case, away from edges
                # Row for 1st PDE:
                # -U0*dw/dz term:
                matrix.addFirstDerivTwoSided(rowIndex, Variable.W, Dimension.Z,
                                             -U0[iIdx, jIdx])
                # dp/dx term:
                matrix.addFirstDerivTwoSided(rowIndex, Variable.P, Dimension.X)
                # w*dU0/dz term:
                matrix.setEntry(rowIndex, rowIndex+Variable.W, dU0[iIdx, jIdx]) 
                #-vd2u/dz^2 term:
                matrix.addSecondDeriv(rowIndex, Variable.U, Dimension.Z, -v)
                b[rowIndex] = -f[iIdx, jIdx]
                # Row for 2nd PDE
                # (1/U0)*dp/dz term:
                matrix.addFirstDerivTwoSided(rowIndex+1, Variable.P,
                                             Dimension.Z,
                                             1.0/U0[iIdx, jIdx])
                # dw/dx term:
                matrix.addFirstDerivTwoSided(rowIndex+1, Variable.W,
                                             Dimension.X)
                # Row for 3rd PDE
                # dw/dz term:
                matrix.addFirstDerivTwoSided(rowIndex+2, Variable.W,
                                             Dimension.Z)
                # du/dx term:
                matrix.addFirstDerivTwoSided(rowIndex+2, Variable.U,
                                             Dimension.X)
            
        

    return matrix, b

#print nparray in a certain format
def printValues(nparray):
    dim1Len = np.size(nparray, 0)
    dim2Len = np.size(nparray, 1)
    zIdx = 0
    while zIdx < dim2Len:
        xIdx = 0
        while xIdx < dim1Len:
            print(f"{nparray[xIdx, zIdx]:g} ",end="");
            xIdx = xIdx + 1
        print();
        zIdx = zIdx + 1
            
matrix, b = initialiseMatrixAndVector()
if DoPrint:
    print("Lx=%f, Lz=%f, Nx=%d, Nz=%d, dx=%s, dz=%s, v=%f" % (Lx, Lz, Nx, Nz, str(dx), str(dz), v));

print("Lx=%f, Lz=%f, Nx=%d, Nz=%d, dx=%s, dz=%s, v=%f, UWindType=%s, TurbineType=%s, PeriodicBC=%s, AltBC1=%s, AltBC2=%s" % (Lx, Lz, Nx, Nz, str(dx), str(dz), v, UWindType, TurbineType, PeriodicBC, AltBC1, AltBC2), file=sys.stderr);

if MatrixDebug:
    print("Banded matrix:");
    matrix.print()
    print("Initial value for b:");
    for jIdx in range(0, Nz):
        for iIdx in range(0, Nx):
            rowIdx = matrix.indexPairToRow(iIdx, jIdx)
            print(f"{b[rowIdx]:g} {b[rowIdx+1]:g} {b[rowIdx+2]:g}");
    
soln = matrix.solve_eq_b(b)
#populate p,w,u
p = np.zeros((Nx,Nz))
w = np.zeros((Nx,Nz))
u = np.zeros((Nx,Nz))
for jIdx in range(0, Nz):
    for iIdx in range(0, Nx):
        rowIdx = matrix.indexPairToRow(iIdx, jIdx)
        p[iIdx, jIdx] = soln[rowIdx]
        w[iIdx, jIdx] = soln[rowIdx+1]
        u[iIdx, jIdx] = soln[rowIdx+2]

#calculates two sided first derivative at (i,j) in 2D array of values in
#specified dimension
def calcFirstDerivTwoSided(i, j, values, dimensionChoice):
    h1, h2 = calc_h1_h2(i, j, dimensionChoice)
    if dimensionChoice == Dimension.X:
        return h1*values[i+1, j]/(h2*(h1+h2)) -             (h1-h2)*values[i, j]/(h1*h2) -             h2*values[i-1,j] / (h1*(h1+h2))
    return h1*values[i, j+1]/(h2*(h1+h2)) -         (h1-h2)*values[i, j]/(h1*h2) -         h2*values[i,j-1] / (h1*(h1+h2))

#calculates second derivative at (i,j) in 2D array of values in Z dimension
def calcSecondDeriv(i, j, values,
                    isFirstDerivZero = False): #if true, simplify formula
    if isFirstDerivZero:
        if j != Nz-1:
            raise Exception("isFirstDerivZero=True only supported for "+
                            "j = Nz-1")
        h1 = z[Nz-1]-z[Nz-2]
        #f''(x)=-2f(x)/(h1*h1)+2f(x-h1)/(h1*h1)
        return -2*values[i, j]/(h1*h1)+2*values[i, j-1]/(h1*h1)
    else:
        h1, h2 = calc_h1_h2(i, j, Dimension.Z)
        return 2*(values[i, j+1]/(h2*(h1+h2)) -
                  values[i, j]/(h1*h2) + values[i,j-1] / (h1*(h1+h2)))
 
if checkValues:
    #check that the PDEs are satisfied
    maxDiff = [0.0, 0.0, 0.0]
    diff = [0.0, 0.0, 0.0]
    for i in range(0, Nx):
        for j in range(0, Nz):
            if i == 0 or (PeriodicBC and i == Nx-1): # At x = 0
                diff[0] = abs(p[i, j]) #p,w,u should all be zero
                diff[1] = abs(w[i, j])
                diff[2] = abs(u[i, j])
            elif j == 0: #At z=0
                dp_dz = (p[i, j+1] - p[i, j]) / (z[1]-z[0])
                diff[0] = abs(dp_dz) # dp_dz should be zero
                diff[1] = abs(w[i, j]) #w,u should all be zero
                diff[2] = abs(u[i, j])
            elif j == Nz-1: #At z=Lz
                du_dz = (u[i, j] - u[i, j-1]) / (z[Nz-1]-z[Nz-2])
                if i == Nx-1: #at corner
                    h1 = x[Nx-1]-x[Nx-2]
                    du_dx = (u[i, j] - u[i-1,j]) / h1
                    dp_dx = (p[i, j] - p[i-1,j]) / h1
                else:
                    du_dx = calcFirstDerivTwoSided(i, j, u, Dimension.X)
                    dp_dx = calcFirstDerivTwoSided(i, j, p, Dimension.X)
                if AltBC2:
                    d2u_dz2 = calcSecondDeriv(i, j, u, True)
                    diff[0] = abs(dp_dx + w[i, j]*dU0[i, j] +
                                  -v*d2u_dz2 + f[i, j])
                else:
                    #dp/dx+wdU0/dz+f=0
                    diff[0] = abs(dp_dx + w[i, j]*dU0[i, j] + f[i, j])
                dw_dz = (w[i, j] - w[i, j-1]) / (z[Nz-1]-z[Nz-2])
                diff[1] = abs(dw_dz)# dw/dz = 0
                if AltBC1:
                    diff[2] = abs(du_dz)# du/dz = 0
                else:
                    diff[2] = abs(du_dx)# du/dx = 0
            elif i == Nx-1: #at x=Lx
                #same as general case but use one sided derivs where necessary
                dw_dz = calcFirstDerivTwoSided(i, j, w, Dimension.Z)
                dp_dz = calcFirstDerivTwoSided(i, j, p, Dimension.Z)
                #du_dz = calcFirstDerivTwoSided(i, j, u, Dimension.Z)
                dtau_dz = v * calcSecondDeriv(i, j, u)
                h1 = x[Nx-1]-x[Nx-2]
                dp_dx = (p[i, j] - p[i-1,j]) / h1
                dw_dx = (w[i, j] - w[i-1,j]) / h1
                du_dx = (u[i, j] - u[i-1,j]) / h1
                diff[0] = abs(dp_dx-U0[i,j]*dw_dz+w[i, j]*dU0[i,j]-
                              dtau_dz+f[i,j])
                diff[1] = abs(dw_dx+(1/U0[i,j])*dp_dz)
                diff[2] = abs(dw_dz+du_dx)
            else:
                #(i,j) away from boundary
                dw_dz = calcFirstDerivTwoSided(i, j, w, Dimension.Z)
                dp_dz = calcFirstDerivTwoSided(i, j, p, Dimension.Z)
                #du_dz = calcFirstDerivTwoSided(i, j, u, Dimension.Z)
                dtau_dz = v * calcSecondDeriv(i, j, u)
                dp_dx = calcFirstDerivTwoSided(i, j, p, Dimension.X)
                dw_dx = calcFirstDerivTwoSided(i, j, w, Dimension.X)
                du_dx = calcFirstDerivTwoSided(i, j, u, Dimension.X)
                diff[0] = abs(dp_dx-U0[i,j]*dw_dz+w[i, j]*dU0[i,j]-
                              dtau_dz+f[i,j])
                diff[1] = abs(dw_dx+(1/U0[i,j])*dp_dz)
                diff[2] = abs(dw_dz+du_dx)
                 
            for k in range(0, len(diff)):
                #print("diff[",i,",",j,"][",k,"]=",diff[k])
                maxDiff[k] = max(maxDiff[k], diff[k])
                
    for k in range(0, len(diff)):
        #eqn 1 is dp/dx-U0*dw/dz+w*dU0/dz-vd2u/dz^2+f=0
        #eqn 2 is dw/dx+(1/U0)*dp/dz = 0
        #eqn 3 is dw/dz+du/dx = 0
        print("Biggest diff in eqn", k+1, ": ",maxDiff[k])

if DoPrint:
    print("Calculated values for p:");
    printValues(p)
    print("\nCalculated values for w:");
    printValues(w)
    print("\nCalculated values for u:");
    printValues(u)
    print("\nExact values for f:");
    printValues(f)
    print("\nExact values for U0 :");
    printValues(U0)
    print("\nExact values for dU0dz:");
    printValues(dU0)

if MatrixDebug:
    print("Final value for b:");
    for jIdx in range(0, Nz):
        for iIdx in range(0, Nx):
            rowIdx = matrix.indexPairToRow(iIdx, jIdx)
            print(f"{soln[rowIdx]:g}\n{soln[rowIdx+1]:g}\n{soln[rowIdx+2]:g}");

#raise Exception("Stop here")
    
# Plot pressure field
plt.figure(figsize=(8, 5))
plt.imshow(p.T, extent=[0, Lx, 0, Lz], origin='lower', aspect='auto', cmap='coolwarm')
plt.colorbar(label='Pressure p')
plt.xlabel('x')
plt.ylabel('z')
plt.title('Pressure Field p(x, z) with Turbine Forcing')
plt.tight_layout()
#plt.show()

 # Plot turbine forcing field
plt.figure(figsize=(6, 4))
plt.pcolormesh(x, z, f.T, shading='auto', cmap='coolwarm')
plt.colorbar(label='Forcing f')
plt.xlabel('x')
plt.ylabel('z')
plt.title('Turbine Forcing Field')
plt.tight_layout()
#plt.show()

# Plot u field
plt.figure(figsize=(6, 4))
plt.pcolormesh(x, z, u.T, shading='auto', cmap='coolwarm')
cbar =plt.colorbar()
cbar.ax.tick_params(labelsize=18)
plt.xlabel('x')
plt.ylabel('z')
plt.title('Velocity Field u(x, z)')
plt.gca().xaxis.set_major_locator(MaxNLocator(nbins=5))
plt.tight_layout()
#plt.show()

# Plot w field
plt.figure(figsize=(6, 4))
if TurbineType == "farm":
    plt.pcolormesh(x, z, w.T, shading='auto', cmap='coolwarm')
else:
    plt.pcolormesh(x, z, w.T, shading='auto', vmin=-0.19, vmax =0.726, cmap='coolwarm')
cbar = plt.colorbar()
cbar.ax.tick_params(labelsize=18)
plt.xlabel('x')
plt.ylabel('z')
plt.title('Velocity Field w(x, z)')
plt.gca().xaxis.set_major_locator(MaxNLocator(nbins=5))
plt.tight_layout()

print(f"Velocity u range: min={u.min()}, max={u.max()}")
print(f"Velocity w range: min={w.min()}, max={w.max()}")
print(f"Pressure range: min={p.min()}, max={p.max()}")
print(f"f range: min={f.min()}, max={f.max()}")

#given a value of x in [0, Lx] finds the corresponding index
#in [0,1,2, ..., Nx-1] (or rather the point on it or before it)
def xIndexFromXValue(xValue):
    return max(np.searchsorted(x, xValue, side='right')-1,0)
#same as xIndexFromXValue but for z
def zIndexFromXValue(zValue):
    return max(np.searchsorted(z, zValue, side='right')-1,0)

#Alexia style plots for comparison
wr = np.transpose(w)
ur = np.transpose(u)
u_B = np.transpose(U0)+ur
#iXstart = int(Nx / 4 - NxScaleFactor*60)
iXstart = xIndexFromXValue((Nx/4-NxScaleFactor*60)*Lx/(Nx-1))
#iXend = int(Nx / 4 + NxScaleFactor*160)
iXend = xIndexFromXValue((Nx/4+NxScaleFactor*160)*Lx/(Nx-1))
#iZend = (Nz + 1) // 12
iZend = zIndexFromXValue((Nz/12+NzScaleFactor)*Lz/(Nz-1)) #index (Nz+1) // 12
# print("iXstart:", iXstart)
# print("iXend:", iXend)
# print("iZend:", iZend)
# print("df_dz_t:", df_dz_t[:iZend, iXstart:iXend])

if TurbineType == "farm" and ShowGraphs:
    df_dz_t = np.transpose(df_dz)
    plt.figure("A1", figsize=(8, 4))
    plt.pcolor(x[iXstart:iXend], z[:iZend], df_dz_t[:iZend, iXstart:iXend], shading='auto', norm=mcolors.CenteredNorm(), cmap='Blues')

    # Overlay the line graph
    line_x = x[iXstart:iXend]
    line_y = (np.tanh((line_x - xt0) / smth_x) - np.tanh((line_x - xtL) / smth_x))
    z_level = 40.0  #scaling of tanh graph
    plt.plot(line_x, [z_level] * line_y, color='lime', linewidth=3)

    cbar = plt.colorbar()
    cbar.ax.tick_params(labelsize=14)
    plt.xlabel('x', fontsize=14)
    plt.ylabel('z', fontsize=14)
    plt.xticks(fontsize=14)
    plt.yticks(fontsize=14)
    ax = plt.gca()
    ax.xaxis.set_major_locator(MaxNLocator(nbins=8))
    plt.tight_layout()

# Show part of the domain (not the whole)
iXstart = xIndexFromXValue((Nx/4-NxScaleFactor*100)*Lx/(Nx-1))
if TurbineType == "farm":
    iXend = xIndexFromXValue((Nx/4+NxScaleFactor*400)*Lx/(Nx-1))
else:
    iXend = xIndexFromXValue((Nx/4+NxScaleFactor*300)*Lx/(Nx-1))
iZend = zIndexFromXValue((Nz/3+NzScaleFactor)*Lz/(Nz-1)) #index (Nz+1) // 3

cmap = plt.get_cmap('coolwarm')

plt.figure("A5")
if TurbineType == "farm":
    plt.pcolor(x[iXstart:iXend], z[:iZend], wr[:iZend, iXstart:iXend], shading='auto', vmin=-0.6, vmax =1.3, cmap=cmap)
else:
    plt.pcolor(x[iXstart:iXend], z[:iZend], wr[:iZend, iXstart:iXend], shading='auto', vmin=-0.8, vmax =0.8, cmap=cmap)
plt.title('Vertical velocity perturbation w')
cbar =plt.colorbar()
cbar.ax.tick_params(labelsize=18)
plt.xlabel('x',fontsize=18)
plt.ylabel('z', fontsize=18)
plt.xticks(fontsize=18)
plt.yticks(fontsize=18)
ax = plt.gca()
ax.xaxis.set_major_locator(MaxNLocator(nbins=3))
if TurbineType == "farm":
    plt.xticks([4500, 6000, 7500])
else:
    plt.xticks([5000, 6000, 7000])
plt.tight_layout()


# plt.figure(6)
# #plt.pcolor(x[iXstart:iXend], z[:iZend], ur1[:iZend, iXstart:iXend], shading='auto',norm=mcolors.CenteredNorm(), cmap=cmap)
# plt.pcolor(x[iXstart:iXend], z[:iZend], ur1[:iZend, iXstart:iXend], shading='auto', vmin=-4, vmax =4, cmap=cmap)
# #plt.title('Horizontal velocity perturbation part')
# cbar =plt.colorbar()
# cbar.ax.tick_params(labelsize=16)
# plt.xlabel('x',fontsize=16)
# plt.ylabel('z', fontsize=16)
# plt.xticks(fontsize=16)
# plt.yticks(fontsize=16)
# ax = plt.gca()
# ax.xaxis.set_major_locator(MaxNLocator(nbins=4))

plt.figure("A7")
#plt.pcolor(x[iXstart:iXend], z[:iZend], ur[:iZend, iXstart:iXend], shading='auto',norm=mcolors.CenteredNorm(), cmap=cmap)
if TurbineType == "farm":
    plt.pcolor(x[iXstart:iXend], z[:iZend], ur[:iZend, iXstart:iXend], shading='auto', vmin=-22, vmax = 22, cmap=cmap)
else:
    plt.pcolor(x[iXstart:iXend], z[:iZend], ur[:iZend, iXstart:iXend], shading='auto', vmin=-4, vmax = 4, cmap=cmap)
    
plt.title('Horizontal velocity perturbation u')
cbar =plt.colorbar()
cbar.ax.tick_params(labelsize=18)
plt.xlabel('x',fontsize=18)
plt.ylabel('z', fontsize=18)
plt.xticks(fontsize=18)
plt.yticks(fontsize=18)
ax = plt.gca()
ax.xaxis.set_major_locator(MaxNLocator(nbins=3))
if TurbineType == "farm":
    plt.xticks([4500, 6000, 7500])
else:
    plt.xticks([5000, 6000, 7000])
plt.tight_layout()

plt.figure("A8")
#plt.pcolor(x[iXstart:iXend], z[:iZend], uB[:iZend, iXstart:iXend], shading='auto',norm=mcolors.CenteredNorm(), cmap=cmap)
plt.pcolor(x[iXstart:iXend], z[:iZend], u_B[:iZend, iXstart:iXend], shading='auto', cmap='Reds')
#plt.title('Horizontal velocity')
cbar =plt.colorbar()
cbar.ax.tick_params(labelsize=18)
plt.xlabel('x',fontsize=18)
plt.ylabel('z', fontsize=18)
plt.xticks(fontsize=18)
plt.yticks(fontsize=18)
ax = plt.gca()
ax.xaxis.set_major_locator(MaxNLocator(nbins=4))

#plt.show()

if SliceGraphs != "none":
    #Slice of perturbation term
    if TurbineType == "farm":
        xlim_mins = [-21, -0.7] #-0.7 value for when doing w
        xlim_maxs= [2, 0.8] #0.8 value for value for when doing w
        #NB sliceXValues are for Lx=20000
        sliceXValues = [3022, 4899, 6084, 6973, 7960]
    else:
        xlim_mins = [-6, -0.2]
        xlim_maxs = [0.2, 1.0]
        #NB sliceXValues are for Lx=20000
        sliceXValues = [3022, 4899, 5096, 5491, 7960]
        
    subName = "I_"+str(Nx)+"_"+str(Nz)
    if PeriodicBC:
        subName = "PBC_"+subName
    myFile = None
    for variableChoice in range (0,2):
        xlim_min = xlim_mins[variableChoice]
        xlim_max = xlim_maxs[variableChoice]
        if variableChoice == 0:
            varToUse = ur
            fileNameExt = ""
        else:
            varToUse = wr
            fileNameExt = "w_"
        if WriteGraphDataToFile:
            if TurbineType == "farm":
                fileName = "data_"+fileNameExt+subName+".txt"
            else:
                fileName = "data_ST_"+fileNameExt+subName+".txt"
            if variableChoice == 0:
                myFile = open(fileName, "w")
            else:
                myFile = open(fileName, "w")

        for sliceXValue in sliceXValues:
            if variableChoice == 0:
                figName = "u, x="+str(sliceXValue)
                varName = "u"
            else:
                figName = "w, x="+str(sliceXValue)
                varName = "w"
            #map sliceXValue into an index (as we vary Nx,
            #we will end up between slices so do interpolation)
            xIdx =  max(np.searchsorted(x, sliceXValue)-1,0)
            slice1 = varToUse[:iZend, xIdx]
            slice2 = varToUse[:iZend, xIdx+1] #slice at next index
            xIdxXValue = x[xIdx]
            h1 = x[xIdx+1] - x[xIdx]
            #simple linear interp between the 2 slices
            interpSlice = slice1+(sliceXValue-xIdxXValue)*(slice2-slice1)/h1
            plt.figure(figName, figsize=(4, 8))
            plt.plot(interpSlice, z[:iZend], linewidth=3, color='m')
            plt.xlabel(figName,fontsize=20)
            plt.ylabel('z', fontsize=20)
            plt.xticks(fontsize=20)
            plt.yticks(fontsize=20)
            plt.xlim(xlim_min, xlim_max)
            ax = plt.gca()
            ax.xaxis.set_major_locator(MaxNLocator(nbins=3))
            plt.tight_layout()
            GraphBroker.writeGraphDataToFile(myFile, figName, subName,
                                             interpSlice.tolist(),
                                             z[:iZend].tolist(),
                                             xlim_min, xlim_max,
                                             varName, 'z')

            #print('x', sliceXValue)

            if SliceGraphs == "both" and variableChoice == 0:
                #Slice of horizontal velocity
                USlice1 = u_B[:iZend, xIdx]
                USlice2 = u_B[:iZend, xIdx+1] #slice at next index
                UInterpSlice = USlice1+(sliceXValue-xIdxXValue)*(USlice2-
                                                                 USlice1)/h1
                figName = "u_B, x="+str(sliceXValue)
                plt.figure(figName, figsize=(4, 8))
                plt.plot(UInterpSlice, z[:iZend], linewidth=3, color='indigo')
                plt.xlabel('u_B',fontsize=20)
                plt.ylabel('z', fontsize=20)
                plt.xticks(fontsize=20)
                plt.yticks(fontsize=20)
                ax = plt.gca()
                ax.xaxis.set_major_locator(MaxNLocator(nbins=3))
                plt.tight_layout()
                #ax.set_yticks([])

        if myFile != None:
            myFile.close()
if ShowGraphs:
    plt.show()


# In[ ]:




