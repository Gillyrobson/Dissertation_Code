#code for merging graphs.
import sys
import json
import matplotlib.pyplot as plt
from matplotlib.cm import get_cmap
from matplotlib.ticker import MaxNLocator
import matplotlib.colors as mcolors

#write inputs to file (multiple calls are allowed with the same file)
#if f is 0, then nothing is done
def writeGraphDataToFile(f, #opened file
                         name, #string - graphs with same name will be merged
                         subName,#string
                         values, #array
                         axis,   #array
                         xlim_min = 0., #number
                         xlim_max = 0.,#number
                         xlabel = "", #string
                         ylabel = ""): #string
    if f != None:
        f.write(name+"\n")
        f.write(subName+"\n")
        json.dump((values, axis), f)
        f.write("\n")
        f.write(str(xlim_min)+"\n")
        f.write(str(xlim_max)+"\n")
        f.write(xlabel+"\n")
        f.write(ylabel+"\n")

#reverse of writeGraphDataToFile
def readGraphDataFromFile(f): #opened file
    name = f.readline().rstrip()
    subName = f.readline().rstrip()
    values, axis = json.loads(f.readline())
    xlim_min = float(f.readline())
    xlim_max = float(f.readline())
    xlabel = f.readline().rstrip()
    ylabel = f.readline().rstrip()
    return name, subName, values, axis, xlim_min, xlim_max, xlabel, ylabel
                
if __name__ == "__main__":
    if len(sys.argv) == 1:
        with open("_test.txt", "w") as f:
            writeGraphDataToFile(f, "name", "subName", [1.1, 2.2, 5.5],
                                 [1.,2.,3.], 0.0, 1.0, "xlabel", "ylabel")
            
        with open("_test.txt", "r") as f:
            name, subName, values, axis, xlim_min,                 xlim_max, xlabel, ylabel = readGraphDataFromFile(f)
            print(name, subName, values, axis, xlim_min, xlim_max,
                  xlabel, ylabel)
    for fileName in sys.argv[1:]:
        with open(fileName, "r") as f:
            finished = False
            firstGraph = True
            while not finished:
                name, subName, values, axis, xlim_min, xlim_max,                    xlabel, ylabel = readGraphDataFromFile(f)
                plt.figure(name, figsize=(4, 8))
                plt.plot(values, axis,
                         linewidth=3, label=subName)
                plt.legend()
                plt.xlabel(xlabel,fontsize=20)
                plt.ylabel(ylabel, fontsize=20)
                plt.xticks(fontsize=20)
                plt.yticks(fontsize=20)
                if xlim_min != 0 or xlim_max != 0:
                    plt.xlim(xlim_min, xlim_max)
                ax = plt.gca()
                ax.xaxis.set_major_locator(MaxNLocator(nbins=3))
                if firstGraph:
                    firstGraph = False
                else:
                    ax.yaxis.set_visible(False)
                plt.tight_layout()
                currentPos = f.tell()
                nextLine = f.readline()
                finished = nextLine == ""
                f.seek(currentPos)
    plt.show()

